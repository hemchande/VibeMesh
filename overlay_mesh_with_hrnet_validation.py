#!/usr/bin/env python3
"""
Overlay 3D SMPL mesh with HRNet 2D pose validation

This combines:
1. 3D mesh overlay from VIBE output
2. HRNet 2D pose overlay for validation/alignment

The HRNet 2D pose helps verify that the mesh is correctly aligned with the body.
"""

import cv2
import joblib
import numpy as np
import argparse
import os
from pathlib import Path
from tqdm import tqdm
import sys
from scipy.interpolate import interp1d

# Add paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).parent.parent / 'simple-HRNet'))

from lib.models.smpl import SMPL, SMPL_MODEL_DIR, get_smpl_faces
from lib.utils.vis import render_image

# HRNet imports
try:
    from SimpleHRNet import SimpleHRNet
    import torch
    HRNET_AVAILABLE = True
except ImportError:
    HRNET_AVAILABLE = False
    print("Warning: SimpleHRNet not available. Will only show mesh overlay.")

def get_coco_skeleton():
    """Get COCO skeleton connections"""
    return [
        [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
        [6, 12], [7, 13],
        [12, 10], [10, 8], [13, 11], [11, 9],
        [6, 5], [7, 6], [5, 7],
        [5, 3], [3, 1], [7, 4], [4, 2],
    ]

def draw_hrnet_pose(frame, keypoints, skeleton=None):
    """Draw HRNet 2D pose with correct coordinate swap"""
    if skeleton is None:
        skeleton = get_coco_skeleton()
    
    if len(keypoints.shape) == 3:
        keypoints = keypoints[0]
    
    # Draw skeleton connections
    for connection in skeleton:
        pt1_idx, pt2_idx = connection[0], connection[1]
        
        if pt1_idx >= len(keypoints) or pt2_idx >= len(keypoints):
            continue
        
        pt1 = keypoints[pt1_idx]
        pt2 = keypoints[pt2_idx]
        
        if len(pt1) >= 2 and len(pt2) >= 2:
            # HRNet returns (Y, X, confidence) - swap to (X, Y) for OpenCV
            y1, x1 = pt1[0], pt1[1]
            y2, x2 = pt2[0], pt2[1]
            
            x1, y1 = int(x1), int(y1)
            x2, y2 = int(x2), int(y2)
            
            conf1 = pt1[2] if len(pt1) > 2 else 1.0
            conf2 = pt2[2] if len(pt2) > 2 else 1.0
            
            if conf1 > 0.1 and conf2 > 0.1 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)  # Yellow skeleton
    
    # Draw keypoints
    for keypoint in keypoints:
        if len(keypoint) >= 2:
            # HRNet returns (Y, X, confidence) - swap to (X, Y) for OpenCV
            y, x = keypoint[0], keypoint[1]
            x, y = int(x), int(y)
            
            conf = keypoint[2] if len(keypoint) > 2 else 1.0
            
            if conf > 0.1 and x > 0 and y > 0:
                cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)  # Green keypoints
    
    return frame

# Import mesh overlay functions from overlay_mesh_on_video.py
sys.path.insert(0, str(Path(__file__).parent))
from overlay_mesh_on_video import (
    generate_mesh_from_pose_beta,
    interpolate_pose_sequence,
    interpolate_camera_sequence,
    apply_temporal_smoothing,
    merge_person_tracks,
)

def overlay_mesh_with_hrnet(vibe_output_path: Path, video_path: Path, output_path: Path,
                            show_hrnet_pose=True, interpolate_frames=True,
                            frame_start=None, frame_end=None):
    """Overlay 3D mesh with HRNet 2D pose validation"""
    
    print("="*70)
    print("Mesh Overlay with HRNet 2D Pose Validation")
    print("="*70)
    
    # Load VIBE output
    print(f"\nLoading VIBE output...")
    vibe_results = joblib.load(vibe_output_path)
    
    # Select best person
    best_pid = None
    max_frames = 0
    for pid, pdata in vibe_results.items():
        num_frames = len(pdata.get('frame_ids', []))
        if num_frames > max_frames:
            max_frames = num_frames
            best_pid = pid
    
    person_data = vibe_results[best_pid]
    pose = person_data['pose']
    betas = person_data['betas']
    frame_ids = person_data['frame_ids']
    orig_cam = person_data.get('orig_cam')
    
    print(f"Selected person {best_pid} with {max_frames} tracked frames")
    
    # Get video info
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    print(f"\nVideo: {width}x{height} @ {fps:.2f} fps, {total_frames} frames")
    
    # Set frame range
    if frame_start is None:
        frame_start = 0
    if frame_end is None:
        frame_end = total_frames - 1
    
    # Load HRNet model if available
    hrnet_model = None
    if show_hrnet_pose and HRNET_AVAILABLE:
        weights_path = Path(__file__).parent.parent / 'simple-HRNet' / 'weights' / 'pose_hrnet_w48_384x288.pth'
        if weights_path.exists():
            print(f"\nLoading HRNet model for 2D pose validation...")
            hrnet_model = SimpleHRNet(
                48, 17,
                str(weights_path),
                multiperson=False,
                device=torch.device('cpu')
            )
            print("✓ HRNet model loaded")
    
    # Process frames with mesh + HRNet overlay
    print(f"\nProcessing frames {frame_start} to {frame_end}...")
    
    # Load SMPL model
    device = 'cpu'
    smpl_model = SMPL(SMPL_MODEL_DIR, batch_size=1, create_transl=False).to(device)
    smpl_model.eval()
    faces = get_smpl_faces()
    if hasattr(faces, 'cpu'):
        faces = faces.cpu().numpy()
    
    # Generate meshes for tracked frames
    print("Generating SMPL meshes...")
    vertices_list = []
    for idx in tqdm(range(len(pose)), desc="Generating meshes"):
        frame_pose = pose[idx:idx+1]
        frame_betas = betas[idx:idx+1] if betas.ndim > 1 else betas.reshape(1, -1)
        frame_vertices = generate_mesh_from_pose_beta(frame_pose, frame_betas, smpl_model, device)
        vertices_list.append(frame_vertices[0])
    
    vertices = np.array(vertices_list)
    
    # Create frame mapping
    frame_vertex_map = {}
    for idx, frame_id in enumerate(frame_ids):
        frame_vertex_map[int(frame_id)] = {
            'vertices': vertices[idx],
            'cam': orig_cam[idx] if orig_cam is not None and idx < len(orig_cam) else None,
        }
    
    # Create output video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
    
    print(f"\nRendering frames with mesh overlay...")
    if show_hrnet_pose:
        print("  (With HRNet 2D pose validation)")
    
    frames_with_mesh = 0
    
    for frame_idx in tqdm(range(frame_start, frame_end + 1), desc="Processing"):
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_second = frame_idx / fps
        frame_copy = frame.copy()
        
        # Render mesh if available
        if frame_idx in frame_vertex_map:
            frame_data = frame_vertex_map[frame_idx]
            frame_vertices = frame_data['vertices']
            frame_cam = frame_data['cam']
            
            if frame_cam is not None:
                try:
                    # Render mesh
                    max_dim = max(width, height)
                    square_frame = cv2.resize(frame_copy, (max_dim, max_dim))
                    
                    rendered = render_image(
                        img=square_frame,
                        verts=frame_vertices,
                        cam=frame_cam,
                        faces=faces,
                        resolution=max_dim
                    )
                    
                    # Crop back to original resolution
                    start_y = (max_dim - height) // 2
                    start_x = (max_dim - width) // 2
                    frame_copy = rendered[start_y:start_y+height, start_x:start_x+width]
                    frames_with_mesh += 1
                except Exception as e:
                    pass  # Use original frame if rendering fails
        
        # Add HRNet 2D pose overlay for validation
        if show_hrnet_pose and hrnet_model is not None:
            try:
                hrnet_keypoints = hrnet_model.predict(frame)
                if hrnet_keypoints is not None and len(hrnet_keypoints) > 0:
                    frame_copy = draw_hrnet_pose(frame_copy, hrnet_keypoints)
            except Exception as e:
                pass  # Continue without HRNet if it fails
        
        # Add frame info
        cv2.putText(frame_copy, f"Frame {frame_idx} ({frame_second:.2f}s)", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        out.write(frame_copy)
    
    cap.release()
    out.release()
    
    print(f"\n✓ Video saved to {output_path}")
    print(f"  - Frames with mesh overlay: {frames_with_mesh}/{frame_end - frame_start + 1}")
    if show_hrnet_pose:
        print(f"  - HRNet 2D pose validation: Enabled")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Overlay 3D mesh with HRNet 2D pose validation'
    )
    parser.add_argument('--vibe_output', type=str, required=True,
                       help='Path to vibe_output.pkl')
    parser.add_argument('--video', type=str, required=True,
                       help='Path to video file')
    parser.add_argument('--output', type=str, required=True,
                       help='Output video path')
    parser.add_argument('--frame_start', type=int, default=None,
                       help='Start frame (optional)')
    parser.add_argument('--frame_end', type=int, default=None,
                       help='End frame (optional)')
    parser.add_argument('--no_hrnet', action='store_true',
                       help='Disable HRNet 2D pose overlay')
    
    args = parser.parse_args()
    
    overlay_mesh_with_hrnet(
        Path(args.vibe_output),
        Path(args.video),
        Path(args.output),
        show_hrnet_pose=not args.no_hrnet,
        frame_start=args.frame_start,
        frame_end=args.frame_end
    )




