#!/usr/bin/env python3
"""
Merge multiple person tracks from VIBE output into a single track
Useful when the same person is tracked with different IDs across frames
"""

import joblib
import numpy as np
import argparse
from pathlib import Path

def merge_person_ids(vibe_output_path, person_ids_to_merge, output_path):
    """
    Merge multiple person IDs into a single merged track
    
    Args:
        vibe_output_path: Path to original vibe_output.pkl
        person_ids_to_merge: List of person IDs to merge (e.g., [2, 7, 11])
        output_path: Path to save merged vibe_output.pkl
    """
    print(f"Loading VIBE output from {vibe_output_path}")
    vibe_results = joblib.load(vibe_output_path)
    
    # Verify all person IDs exist
    missing_ids = [pid for pid in person_ids_to_merge if pid not in vibe_results]
    if missing_ids:
        raise ValueError(f"Person IDs not found: {missing_ids}")
    
    print(f"Merging person IDs: {person_ids_to_merge}")
    
    # Collect all data from all person IDs
    all_frame_data = []  # List of (frame_id, person_id, data_dict)
    
    for person_id in person_ids_to_merge:
        person_data = vibe_results[person_id]
        frame_ids = person_data.get('frame_ids', [])
        
        if isinstance(frame_ids, np.ndarray):
            frame_ids = frame_ids.tolist()
        
        # Get all data arrays
        pose = person_data.get('pose', [])
        betas = person_data.get('betas', [])
        pred_cam = person_data.get('pred_cam', [])
        orig_cam = person_data.get('orig_cam', [])
        verts = person_data.get('verts', [])
        joints3d = person_data.get('joints3d', [])
        joints2d = person_data.get('joints2d_img_coord', [])
        bboxes = person_data.get('bboxes', [])
        
        print(f"  Person {person_id}: {len(frame_ids)} frames ({min(frame_ids) if frame_ids else 'N/A'}-{max(frame_ids) if frame_ids else 'N/A'})")
        
        # Store data for each frame
        for idx, frame_id in enumerate(frame_ids):
            frame_data = {
                'frame_id': frame_id,
                'person_id': person_id,
                'pose': pose[idx] if idx < len(pose) else None,
                'betas': betas[idx] if idx < len(betas) else None,
                'pred_cam': pred_cam[idx] if idx < len(pred_cam) else None,
                'orig_cam': orig_cam[idx] if idx < len(orig_cam) else None,
                'verts': verts[idx] if idx < len(verts) else None,
                'joints3d': joints3d[idx] if idx < len(joints3d) else None,
                'joints2d': joints2d[idx] if idx < len(joints2d) else None,
                'bbox': bboxes[idx] if idx < len(bboxes) else None,
            }
            all_frame_data.append(frame_data)
    
    # Sort by frame ID
    all_frame_data.sort(key=lambda x: x['frame_id'])
    
    print(f"\nTotal frames to merge: {len(all_frame_data)}")
    print(f"Frame range: {all_frame_data[0]['frame_id']}-{all_frame_data[-1]['frame_id']}")
    
    # Check for gaps
    frame_ids_only = [d['frame_id'] for d in all_frame_data]
    gaps = []
    for i in range(len(frame_ids_only) - 1):
        gap = frame_ids_only[i+1] - frame_ids_only[i]
        if gap > 1:
            gaps.append((frame_ids_only[i], frame_ids_only[i+1], gap - 1))
    
    if gaps:
        print(f"Gaps detected: {len(gaps)}")
        for start, end, gap_size in gaps[:5]:  # Show first 5 gaps
            print(f"  Frames {start}-{end}: {gap_size} missing frames")
        if len(gaps) > 5:
            print(f"  ... and {len(gaps) - 5} more gaps")
    
    # Build merged person data
    merged_frame_ids = []
    merged_pose = []
    merged_betas = []
    merged_pred_cam = []
    merged_orig_cam = []
    merged_verts = []
    merged_joints3d = []
    merged_joints2d = []
    merged_bboxes = []
    
    for frame_data in all_frame_data:
        merged_frame_ids.append(frame_data['frame_id'])
        
        if frame_data['pose'] is not None:
            merged_pose.append(frame_data['pose'])
        if frame_data['betas'] is not None:
            merged_betas.append(frame_data['betas'])
        if frame_data['pred_cam'] is not None:
            merged_pred_cam.append(frame_data['pred_cam'])
        if frame_data['orig_cam'] is not None:
            merged_orig_cam.append(frame_data['orig_cam'])
        if frame_data['verts'] is not None:
            merged_verts.append(frame_data['verts'])
        if frame_data['joints3d'] is not None:
            merged_joints3d.append(frame_data['joints3d'])
        if frame_data['joints2d'] is not None:
            merged_joints2d.append(frame_data['joints2d'])
        if frame_data['bbox'] is not None:
            merged_bboxes.append(frame_data['bbox'])
    
    # Convert to numpy arrays
    merged_frame_ids = np.array(merged_frame_ids)
    
    # Create merged person data dict
    merged_person_data = {
        'frame_ids': merged_frame_ids,
    }
    
    # Add arrays if they exist
    if merged_pose:
        merged_person_data['pose'] = np.array(merged_pose)
    if merged_betas:
        merged_betas_array = np.array(merged_betas)
        if merged_betas_array.ndim == 1:
            merged_betas_array = merged_betas_array.reshape(1, -1)
        merged_person_data['betas'] = merged_betas_array
    if merged_pred_cam:
        merged_person_data['pred_cam'] = np.array(merged_pred_cam)
    if merged_orig_cam:
        merged_person_data['orig_cam'] = np.array(merged_orig_cam)
    if merged_verts:
        merged_person_data['verts'] = np.array(merged_verts)
    if merged_joints3d:
        merged_person_data['joints3d'] = np.array(merged_joints3d)
    if merged_joints2d:
        merged_person_data['joints2d_img_coord'] = np.array(merged_joints2d)
    if merged_bboxes:
        merged_person_data['bboxes'] = np.array(merged_bboxes)
    
    # Create merged vibe_results with merged person as ID 0
    merged_vibe_results = {
        0: merged_person_data
    }
    
    # Save merged output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(merged_vibe_results, output_path)
    
    print(f"\n✅ Merged track saved to: {output_path}")
    print(f"   Merged person ID: 0 (combines persons {person_ids_to_merge})")
    print(f"   Total frames: {len(merged_frame_ids)}")
    
    return merged_vibe_results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Merge multiple person tracks from VIBE output',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python merge_person_tracks.py \\
      --vibe_output output/vibe_output.pkl \\
      --person_ids 2 7 11 \\
      --output output/vibe_output_merged.pkl
        """
    )
    parser.add_argument('--vibe_output', type=str, required=True,
                       help='Path to original vibe_output.pkl file')
    parser.add_argument('--person_ids', type=int, nargs='+', required=True,
                       help='Person IDs to merge (e.g., 2 7 11)')
    parser.add_argument('--output', type=str, required=True,
                       help='Path to save merged vibe_output.pkl file')
    
    args = parser.parse_args()
    
    merge_person_ids(
        Path(args.vibe_output),
        args.person_ids,
        Path(args.output)
    )


