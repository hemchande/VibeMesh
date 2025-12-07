#!/usr/bin/env python3
"""
Overlay 3D SMPL mesh on original video

Renders the full 3D human body mesh and overlays it on the original video frames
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

# Add VIBE to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(Path(__file__).parent.parent / 'simple-HRNet'))

from lib.models.smpl import SMPL, SMPL_MODEL_DIR, get_smpl_faces
from lib.utils.vis import render_image

# Optional HRNet for 2D pose validation
try:
    from SimpleHRNet import SimpleHRNet
    import torch
    HRNET_AVAILABLE = True
except ImportError:
    HRNET_AVAILABLE = False

def generate_mesh_from_pose_beta(pose, betas, smpl_model, device='cpu'):
    """
    Generate SMPL mesh vertices from pose and beta parameters
    """
    import torch
    
    if pose.ndim == 1:
        pose = pose[np.newaxis, :]
    if betas.ndim == 1:
        betas = betas[np.newaxis, :]
    
    pose_torch = torch.from_numpy(pose).float().to(device)
    betas_torch = torch.from_numpy(betas).float().to(device)
    
    global_orient = pose_torch[:, :3]
    body_pose = pose_torch[:, 3:]
    
    smpl_output = smpl_model(
        betas=betas_torch,
        body_pose=body_pose,
        global_orient=global_orient,
        pose2rot=True
    )
    
    vertices = smpl_output.vertices.detach().cpu().numpy()
    return vertices

def interpolate_pose_sequence(pose_sequence: np.ndarray, frame_ids: np.ndarray, 
                              target_frame_ids: np.ndarray, interpolation_method='cubic') -> np.ndarray:
    """
    Interpolate pose sequence to fill missing frames with improved handling for fast motions
    
    Args:
        pose_sequence: Pose parameters (n_frames, 72)
        frame_ids: Original frame IDs where pose is available
        target_frame_ids: Target frame IDs to interpolate to
        interpolation_method: 'linear', 'cubic', or 'quadratic' (default: 'cubic' for better motion handling)
    
    Returns:
        Interpolated pose sequence (len(target_frame_ids), 72)
    """
    if len(pose_sequence) == 0:
        return np.zeros((len(target_frame_ids), 72))
    
    # For very few points, use linear; for more points, use cubic/quadratic for smoother motion
    if len(pose_sequence) < 4:
        interpolation_method = 'linear'
    elif len(pose_sequence) < 5 and interpolation_method == 'cubic':
        interpolation_method = 'quadratic'
    
    # Use improved interpolation for each pose parameter
    interpolated = np.zeros((len(target_frame_ids), pose_sequence.shape[1]))
    for i in range(pose_sequence.shape[1]):
        try:
            interp_func = interp1d(
                frame_ids, 
                pose_sequence[:, i], 
                kind=interpolation_method,
                bounds_error=False, 
                fill_value='extrapolate'
            )
            interpolated[:, i] = interp_func(target_frame_ids)
        except ValueError:
            # Fallback to linear if cubic/quadratic fails (e.g., duplicate x values)
            interp_func = interp1d(
                frame_ids, 
                pose_sequence[:, i], 
                kind='linear',
                bounds_error=False, 
                fill_value='extrapolate'
            )
            interpolated[:, i] = interp_func(target_frame_ids)
    
    return interpolated

def interpolate_camera_sequence(cam_sequence: np.ndarray, frame_ids: np.ndarray,
                                target_frame_ids: np.ndarray) -> np.ndarray:
    """
    Interpolate camera parameters to fill missing frames
    
    Args:
        cam_sequence: Camera parameters (n_frames, 3)
        frame_ids: Original frame IDs where camera is available
        target_frame_ids: Target frame IDs to interpolate to
    
    Returns:
        Interpolated camera sequence (len(target_frame_ids), 3)
    """
    if len(cam_sequence) == 0 or cam_sequence is None:
        return None
    
    interpolated = np.zeros((len(target_frame_ids), cam_sequence.shape[1]))
    for i in range(cam_sequence.shape[1]):
        interp_func = interp1d(
            frame_ids,
            cam_sequence[:, i],
            kind='linear',
            bounds_error=False,
            fill_value='extrapolate'
        )
        interpolated[:, i] = interp_func(target_frame_ids)
    
    return interpolated

def apply_temporal_smoothing(pose_sequence: np.ndarray, window_size: int = 3) -> np.ndarray:
    """
    Apply temporal smoothing to reduce jitter during fast motions and blur
    
    Args:
        pose_sequence: Pose parameters (n_frames, 72)
        window_size: Size of smoothing window (default: 3, use 5 for more smoothing)
    
    Returns:
        Smoothed pose sequence
    """
    if len(pose_sequence) <= window_size:
        return pose_sequence
    
    smoothed = pose_sequence.copy()
    half_window = window_size // 2
    
    # Keep first and last frames unchanged
    for i in range(half_window, len(pose_sequence) - half_window):
        # Moving average for pose parameters to reduce jitter
        smoothed[i] = np.mean(pose_sequence[i-half_window:i+half_window+1], axis=0)
    
    return smoothed

def merge_person_tracks(vibe_results: dict, max_gap: int = 10) -> dict:
    """
    Merge tracking segments for the same person across frame gaps
    
    Args:
        vibe_results: VIBE results dictionary with multiple people
        max_gap: Maximum frame gap to consider as same person (default: 10)
    
    Returns:
        Dictionary with merged person tracks
    """
    # Group people by similar appearance/shape (betas) and temporal proximity
    merged = {}
    
    for pid, pdata in vibe_results.items():
        frame_ids = pdata.get('frame_ids', np.array([]))
        if len(frame_ids) == 0:
            continue
        
        # Check if this person's track should be merged with existing
        merged_with = None
        for merged_pid, merged_data in merged.items():
            merged_frames = merged_data['frame_ids']
            # Check temporal overlap or proximity
            min_dist = min([abs(f1 - f2) for f1 in frame_ids for f2 in merged_frames])
            if min_dist <= max_gap:
                # Check if betas are similar (same person)
                betas1 = pdata.get('betas', np.zeros(10))
                betas2 = merged_data.get('betas', np.zeros(10))
                if betas1.ndim > 1:
                    betas1 = betas1[0]
                if betas2.ndim > 1:
                    betas2 = betas2[0]
                
                beta_similarity = np.dot(betas1, betas2) / (np.linalg.norm(betas1) * np.linalg.norm(betas2) + 1e-8)
                if beta_similarity > 0.9:  # Similar body shape
                    merged_with = merged_pid
                    break
        
        if merged_with is not None:
            # Merge with existing person
            merged_data = merged[merged_with]
            # Combine frame IDs and sort
            merged_frames = merged_data.get('frame_ids', np.array([]))
            if not isinstance(merged_frames, np.ndarray):
                merged_frames = np.array(merged_frames)
            if not isinstance(frame_ids, np.ndarray):
                frame_ids = np.array(frame_ids)
            
            all_frames = np.concatenate([merged_frames, frame_ids])
            unique_frames = np.unique(all_frames)
            merged_data['frame_ids'] = np.sort(unique_frames)
            
            # Merge pose and betas - use the longer track for simplicity
            # TODO: Could interpolate and merge, but that's complex
            if len(frame_ids) > len(merged_frames):
                merged_data.update({
                    'pose': pdata.get('pose'),
                    'betas': pdata.get('betas'),
                    'pred_cam': pdata.get('pred_cam'),
                    'orig_cam': pdata.get('orig_cam'),
                })
        else:
            # New person track
            merged[pid] = pdata.copy()
    
    return merged

def apply_temporal_smoothing(pose_sequence: np.ndarray, window_size: int = 3) -> np.ndarray:
    """
    Apply temporal smoothing to reduce jitter during fast motions
    
    Args:
        pose_sequence: Pose parameters (n_frames, 72)
        window_size: Size of smoothing window (default: 3)
    
    Returns:
        Smoothed pose sequence
    """
    if len(pose_sequence) <= window_size:
        return pose_sequence
    
    smoothed = pose_sequence.copy()
    half_window = window_size // 2
    
    for i in range(half_window, len(pose_sequence) - half_window):
        # Moving average for pose parameters
        smoothed[i] = np.mean(pose_sequence[i-half_window:i+half_window+1], axis=0)
    
    return smoothed

def draw_hrnet_pose_overlay(frame, hrnet_model, keypoint_color=(0, 255, 0), skeleton_color=(255, 255, 0)):
    """Draw HRNet 2D pose overlay with correct coordinate swap (Y, X) -> (X, Y)"""
    if hrnet_model is None:
        return frame
    
    try:
        keypoints = hrnet_model.predict(frame)
        if keypoints is None or len(keypoints) == 0:
            return frame
        
        # Get first person's keypoints
        if len(keypoints.shape) == 3:
            person_kp = keypoints[0]
        else:
            person_kp = keypoints
        
        # COCO skeleton connections
        skeleton = [
            [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],
            [6, 12], [7, 13],
            [12, 10], [10, 8], [13, 11], [11, 9],
            [6, 5], [7, 6], [5, 7],
            [5, 3], [3, 1], [7, 4], [4, 2],
        ]
        
        # Draw skeleton connections
        for connection in skeleton:
            pt1_idx, pt2_idx = connection[0], connection[1]
            if pt1_idx >= len(person_kp) or pt2_idx >= len(person_kp):
                continue
            
            pt1 = person_kp[pt1_idx]
            pt2 = person_kp[pt2_idx]
            
            if len(pt1) >= 2 and len(pt2) >= 2:
                # HRNet returns (Y, X, confidence) - swap to (X, Y) for OpenCV
                y1, x1 = pt1[0], pt1[1]
                y2, x2 = pt2[0], pt2[1]
                
                x1, y1 = int(x1), int(y1)
                x2, y2 = int(x2), int(y2)
                
                conf1 = pt1[2] if len(pt1) > 2 else 1.0
                conf2 = pt2[2] if len(pt2) > 2 else 1.0
                
                if conf1 > 0.1 and conf2 > 0.1 and x1 > 0 and y1 > 0 and x2 > 0 and y2 > 0:
                    cv2.line(frame, (x1, y1), (x2, y2), skeleton_color, 2)
        
        # Draw keypoints
        for keypoint in person_kp:
            if len(keypoint) >= 2:
                # HRNet returns (Y, X, confidence) - swap to (X, Y) for OpenCV
                y, x = keypoint[0], keypoint[1]
                x, y = int(x), int(y)
                
                conf = keypoint[2] if len(keypoint) > 2 else 1.0
                
                if conf > 0.1 and x > 0 and y > 0:
                    cv2.circle(frame, (x, y), 4, keypoint_color, -1)
    
    except Exception as e:
        pass  # Continue without HRNet overlay if it fails
    
    return frame

def overlay_mesh_on_video(vibe_output_path: Path, video_path: Path, output_path: Path, 
                          use_base_pose=True, variation_idx=None, interpolate_frames=True,
                          frame_start=None, frame_end=None, person_id=None,
                          interpolation_method='cubic', apply_smoothing=True, smoothing_window=3,
                          show_hrnet_validation=False):
    """
    Overlay SMPL mesh on original video with improved tracking and interpolation
    
    Args:
        vibe_output_path: Path to vibe_output.pkl file
        video_path: Path to original video file
        output_path: Path to output video file
        use_base_pose: If True, use original pose. If False, use variation pose.
        variation_idx: If provided, use this variation index (0-9)
        interpolate_frames: If True, interpolate pose for missing frames (default: True)
        frame_start: Start frame number (None = from beginning)
        frame_end: End frame number (None = to end)
        person_id: Specific person ID to use (None = auto-select best)
    """
    print(f"Loading VIBE output from {vibe_output_path}")
    vibe_results = joblib.load(vibe_output_path)
    
    # Optionally merge person tracks that might be the same person
    if len(vibe_results) > 1:
        print(f"Found {len(vibe_results)} tracked people. Attempting to merge related tracks...")
        vibe_results = merge_person_tracks(vibe_results, max_gap=10)
        print(f"After merging: {len(vibe_results)} distinct people")
    
    # Select person to track
    if person_id is not None and person_id in vibe_results:
        selected_person_id = person_id
        person_data = vibe_results[person_id]
        max_frames = len(person_data.get('frame_ids', []))
        print(f"Using specified person {person_id} with {max_frames} tracked frames")
    else:
        # Automatically select the person with the most tracked frames
        best_person_id = None
        max_frames = 0
        for pid, pdata in vibe_results.items():
            num_frames = len(pdata.get('frame_ids', []))
            if num_frames > max_frames:
                max_frames = num_frames
                best_person_id = pid
        
        if best_person_id is None:
            # Fallback to first person if no frame data found
            best_person_id = list(vibe_results.keys())[0]
        
        selected_person_id = best_person_id
        person_data = vibe_results[selected_person_id]
        
        print(f"Auto-selected person {selected_person_id} with {max_frames} tracked frames (out of {len(vibe_results)} people detected)")
    
    # Check if we're using a variation
    if variation_idx is not None:
        # Load variation
        variation_dir = vibe_output_path.parent.parent.parent / "variations" / "split_jump_full"
        variation_file = variation_dir / f"variation_{variation_idx+1:02d}.pkl"
        
        if variation_file.exists():
            print(f"Loading variation {variation_idx+1} from {variation_file}")
            variation_data = joblib.load(variation_file)
            pose = variation_data['pose']
            betas = variation_data['betas']
            frame_ids = variation_data.get('frame_ids', np.arange(len(pose)))
        else:
            print(f"Warning: Variation file not found, using base pose")
            use_base_pose = True
    
    if use_base_pose:
        pose = person_data['pose']
        betas = person_data['betas']
        frame_ids = person_data['frame_ids']
        # Ensure frame_ids is numpy array
        if not isinstance(frame_ids, np.ndarray):
            frame_ids = np.array(frame_ids).copy()
        
        # Ensure pose and frame_ids have matching lengths
        if len(pose) != len(frame_ids):
            min_len = min(len(pose), len(frame_ids))
            print(f"Warning: pose ({len(pose)}) and frame_ids ({len(frame_ids)}) length mismatch, using first {min_len} entries")
            pose = pose[:min_len]
            frame_ids = frame_ids[:min_len]
            if betas.ndim > 1 and len(betas) > min_len:
                betas = betas[:min_len]
    
    # Get camera parameters
    pred_cam = person_data.get('pred_cam')
    orig_cam = person_data.get('orig_cam', pred_cam)
    
    # Ensure orig_cam matches pose length if it exists
    if orig_cam is not None and len(orig_cam) != len(pose):
        if len(orig_cam) > len(pose):
            orig_cam = orig_cam[:len(pose)]
        else:
            # Pad with last value if shorter
            last_cam = orig_cam[-1] if len(orig_cam) > 0 else orig_cam[0]
            orig_cam = np.concatenate([orig_cam, np.tile(last_cam, (len(pose) - len(orig_cam), 1))])
    
    print(f"Found {len(pose)} frames of pose data (frame IDs: {frame_ids.min()}-{frame_ids.max()})")
    
    # Load video to get frame range
    print(f"Loading video from {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    print(f"Video: {width}x{height} @ {fps} fps, {total_frames} frames")
    
    # Apply frame range selection
    if frame_start is None:
        frame_start = 0
    if frame_end is None:
        frame_end = total_frames - 1
    
    frame_start = max(0, min(frame_start, total_frames - 1))
    frame_end = max(frame_start, min(frame_end, total_frames - 1))
    
    # Create target frame range
    target_frame_ids = np.arange(frame_start, frame_end + 1)
    print(f"Processing frames {frame_start} to {frame_end} ({len(target_frame_ids)} frames)")
    
    # Interpolate to fill missing frames if requested
    if interpolate_frames and len(frame_ids) < len(target_frame_ids):
        print(f"Interpolating pose from {len(frame_ids)} tracked frames to {len(target_frame_ids)} total frames...")
        print(f"Using {interpolation_method} interpolation for better fast motion handling")
        
        # Interpolate pose with improved method for fast motions
        pose_interp = interpolate_pose_sequence(pose, frame_ids, target_frame_ids, 
                                                interpolation_method=interpolation_method)
        
        # Apply temporal smoothing to reduce jitter during fast motions
        if apply_smoothing and len(pose_interp) > smoothing_window:
            print(f"Applying temporal smoothing (window={smoothing_window}) to reduce jitter...")
            pose_interp = apply_temporal_smoothing(pose_interp, window_size=smoothing_window)
        
        # Interpolate betas (use average if multiple frames, otherwise constant)
        if betas.ndim == 1:
            betas_interp = np.tile(betas, (len(target_frame_ids), 1))
        else:
            # Average betas and tile
            avg_betas = np.mean(betas, axis=0)
            betas_interp = np.tile(avg_betas, (len(target_frame_ids), 1))
        
        # Interpolate camera parameters
        if orig_cam is not None and len(orig_cam) > 0:
            orig_cam_interp = interpolate_camera_sequence(orig_cam, frame_ids, target_frame_ids)
        else:
            orig_cam_interp = None
        
        # Use interpolated data
        pose = pose_interp
        betas = betas_interp
        frame_ids = target_frame_ids
        orig_cam = orig_cam_interp
        
        print(f"Interpolation complete. Now have pose data for {len(pose)} frames")
    else:
        # Filter to only tracked frames within range
        mask = (frame_ids >= frame_start) & (frame_ids <= frame_end)
        frame_ids = frame_ids[mask]
        pose = pose[mask]
        if betas.ndim > 1:
            betas = betas[mask]
        if orig_cam is not None:
            orig_cam = orig_cam[mask]
    
    # Load HRNet model for validation (optional)
    hrnet_model = None
    if show_hrnet_validation and HRNET_AVAILABLE:
        weights_path = Path(__file__).parent.parent / 'simple-HRNet' / 'weights' / 'pose_hrnet_w48_384x288.pth'
        if weights_path.exists():
            print("Loading HRNet model for 2D pose validation...")
            hrnet_model = SimpleHRNet(
                48, 17,
                str(weights_path),
                multiperson=False,
                device=torch.device('cpu')
            )
            print("✓ HRNet model loaded")
    
    # Load SMPL model
    device = 'cpu'
    smpl_model = SMPL(SMPL_MODEL_DIR, batch_size=1, create_transl=False).to(device)
    smpl_model.eval()
    faces = get_smpl_faces()
    if hasattr(faces, 'cpu'):
        faces = faces.cpu().numpy()
    
    # Generate meshes for all frames (batch process for efficiency)
    print("Generating SMPL meshes...")
    all_vertices = []
    batch_size = 32
    
    for i in tqdm(range(0, len(pose), batch_size), desc="Generating meshes"):
        batch_pose = pose[i:i+batch_size]
        batch_betas = betas[i:i+batch_size] if betas.ndim > 1 else betas
        batch_vertices = generate_mesh_from_pose_beta(
            batch_pose, batch_betas, smpl_model, device=device
        )
        all_vertices.append(batch_vertices)
    
    vertices = np.concatenate(all_vertices, axis=0)  # (n_frames, 6890, 3)
    
    # Create output video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    # Create frame mapping
    frame_vertex_map = {}
    for idx, frame_id in enumerate(frame_ids):
        if idx < len(vertices):
            frame_vertex_map[int(frame_id)] = {
                'vertices': vertices[idx],
                'cam': orig_cam[idx] if orig_cam is not None and idx < len(orig_cam) else None,
            }
    
    # Reopen video for processing
    cap = cv2.VideoCapture(str(video_path))
    
    # Process each frame
    print("Rendering frames with mesh overlay...")
    frame_idx = 0
    frames_processed = 0
    
    # Skip to start frame
    if frame_start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
        frame_idx = frame_start
    
    while frame_idx <= frame_end:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Check if we have pose data for this frame
        if frame_idx in frame_vertex_map:
            frame_data = frame_vertex_map[frame_idx]
            frame_vertices = frame_data['vertices']
            frame_cam = frame_data['cam']
            
            if frame_cam is not None:
                # Render mesh on frame
                try:
                    # Resize frame to square for rendering, then resize back
                    # render_image requires square input/output
                    max_dim = max(width, height)
                    square_frame = cv2.resize(frame, (max_dim, max_dim))
                    
                    rendered_square = render_image(
                        img=square_frame,
                        verts=frame_vertices,
                        cam=frame_cam,
                        faces=faces,
                        resolution=max_dim
                    )
                    
                    # Crop or resize back to original video dimensions
                    # Center crop the square to get the correct aspect ratio
                    start_y = (max_dim - height) // 2
                    start_x = (max_dim - width) // 2
                    rendered_frame = rendered_square[start_y:start_y+height, start_x:start_x+width]
                    
                    frame = rendered_frame
                except Exception as e:
                    print(f"Warning: Failed to render frame {frame_idx}: {e}")
                    # Continue with original frame if rendering fails
            frames_processed += 1
        
        # Add HRNet 2D pose overlay for validation (with coordinate fix) - applies to ALL frames
        if show_hrnet_validation:
            frame = draw_hrnet_pose_overlay(frame, hrnet_model)
        
        # Write frame
        out.write(frame)
        frame_idx += 1
        
        if frame_idx % 30 == 0:
            progress_range = f"{frame_start}-{frame_end}" if frame_start != 0 or frame_end != total_frames - 1 else "all"
            print(f"Processed frame {frame_idx}/{frame_end+1} (range: {progress_range}) - {frames_processed} with mesh overlay")
        
        # Stop if we've reached the end frame
        if frame_idx > frame_end:
            break
    
    cap.release()
    out.release()
    
    print(f"\n✓ Video saved to {output_path}")
    total_range = frame_end - frame_start + 1
    print(f"  - Frames with mesh overlay: {frames_processed}/{total_range} (in range {frame_start}-{frame_end})")
    print(f"  - Total video frames: {total_frames}")
    print(f"  - Interpolation: {'Enabled' if interpolate_frames else 'Disabled'}")

def main():
    parser = argparse.ArgumentParser(
        description='Overlay 3D SMPL mesh on original video with improved tracking and interpolation'
    )
    parser.add_argument('--vibe_output', type=str, required=True,
                       help='Path to vibe_output.pkl file')
    parser.add_argument('--video', type=str, required=True,
                       help='Path to original video file')
    parser.add_argument('--output', type=str, required=True,
                       help='Path to output video file')
    parser.add_argument('--variation', type=int, default=None,
                       help='Use variation index (0-9) instead of base pose')
    parser.add_argument('--interpolate', action='store_true', default=True,
                       help='Interpolate pose for missing frames (default: True)')
    parser.add_argument('--no_interpolate', action='store_false', dest='interpolate',
                       help='Disable interpolation (only show mesh on tracked frames)')
    parser.add_argument('--frame_start', type=int, default=None,
                       help='Start frame number (None = from beginning)')
    parser.add_argument('--frame_end', type=int, default=None,
                       help='End frame number (None = to end)')
    parser.add_argument('--person_id', type=int, default=None,
                       help='Specific person ID to use (None = auto-select best)')
    parser.add_argument('--interpolation_method', type=str, default='cubic',
                       choices=['linear', 'quadratic', 'cubic'],
                       help='Interpolation method: linear (fast), quadratic (balanced), cubic (best for fast motions, default)')
    parser.add_argument('--smoothing_window', type=int, default=5,
                       help='Temporal smoothing window size for reducing jitter during fast motions (default: 5, use 3 for less smoothing)')
    parser.add_argument('--no_smoothing', action='store_true',
                       help='Disable temporal smoothing (may cause jitter during fast motions)')
    parser.add_argument('--show_hrnet', action='store_true', default=False,
                       help='Show HRNet 2D pose overlay for validation')
    
    args = parser.parse_args()
    
    vibe_output_path = Path(args.vibe_output)
    video_path = Path(args.video)
    output_path = Path(args.output)
    
    if not vibe_output_path.exists():
        print(f"Error: VIBE output not found: {vibe_output_path}")
        return
    
    if not video_path.exists():
        print(f"Error: Video not found: {video_path}")
        return
    
    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    overlay_mesh_on_video(
        vibe_output_path=vibe_output_path,
        video_path=video_path,
        output_path=output_path,
        use_base_pose=(args.variation is None),
        variation_idx=args.variation,
        interpolate_frames=args.interpolate,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        person_id=args.person_id,
        interpolation_method=args.interpolation_method,
        apply_smoothing=not args.no_smoothing,
        smoothing_window=args.smoothing_window,
        show_hrnet_validation=False  # HRNet validation disabled by default
    )

if __name__ == '__main__':
    # If run directly without args, use split_jump_full defaults
    import sys
    if len(sys.argv) == 1:
        vibe_dir = Path(__file__).parent
        
        # Find split jump full video
        practice_dir = vibe_dir.parent / "Practice2"
        video_file = practice_dir / "FX_Split_Jump_Full_1.mov"
        
        if video_file.exists():
            vibe_output_file = vibe_dir / "technique_comparisons" / "vibe_outputs" / "FX_Split_Jump_Full_1" / "FX_Split_Jump_Full_1.mov" / "vibe_output.pkl"
            output_file = vibe_dir / "technique_comparisons" / "visualizations" / "split_jump_full" / "mesh_overlay_base.mp4"
            
            print("="*70)
            print("Overlaying Mesh on Split Jump Full Video")
            print("="*70)
            print(f"Video: {video_file}")
            print(f"VIBE output: {vibe_output_file}")
            print(f"Output: {output_file}")
            print()
            
            if vibe_output_file.exists():
                overlay_mesh_on_video(
                    vibe_output_path=vibe_output_file,
                    video_path=video_file,
                    output_path=output_file,
                    use_base_pose=True
                )
            else:
                print(f"Error: VIBE output not found: {vibe_output_file}")
        else:
            print(f"Error: Video not found: {video_file}")
    else:
        main()

