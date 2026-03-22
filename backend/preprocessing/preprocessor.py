import cv2
import numpy as np
from PIL import Image
import os


class Preprocessor:
    """
    Preprocesses medical images and videos for feature extraction
    """
    
    def __init__(self, target_size=(256, 256)):
        self.target_size = target_size
    
    def preprocess(self, filepath):
        """
        Main preprocessing method
        
        Args:
            filepath: Path to the image or video file
            
        Returns:
            dict: Preprocessed data containing frames and metadata
        """
        file_extension = os.path.splitext(filepath)[1].lower()
        
        if file_extension in ['.mp4', '.avi', '.mov', '.mkv']:
            return self._preprocess_video(filepath)
        else:
            return self._preprocess_image(filepath)
    
    def _preprocess_image(self, filepath):
        """
        Preprocess a single image
        
        Args:
            filepath: Path to the image file
            
        Returns:
            dict: Preprocessed image data
        """
        # Read image
        image = cv2.imread(filepath)
        
        if image is None:
            raise ValueError(f"Could not read image from {filepath}")
        
        # Resize
        resized = cv2.resize(image, self.target_size)
        
        # Normalize
        normalized = resized.astype(np.float32) / 255.0
        
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(normalized, cv2.COLOR_BGR2RGB)
        
        return {
            'frames': [rgb_image],
            'num_frames': 1,
            'frame_shape': rgb_image.shape,
            'metadata': {
                'type': 'image',
                'original_size': image.shape,
                'processed_size': self.target_size
            }
        }
    
    def _preprocess_video(self, filepath):
        """
        Preprocess a video file
        
        Args:
            filepath: Path to the video file
            
        Returns:
            dict: Preprocessed video frames
        """
        cap = cv2.VideoCapture(filepath)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video from {filepath}")
        
        frames = []
        frame_count = 0
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Sample frames every N frames (to get temporal diversity)
        sample_interval = max(1, total_frames // 10)  # Get 10 frames max
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            if frame_count % sample_interval == 0:
                # Resize
                resized = cv2.resize(frame, self.target_size)
                
                # Normalize
                normalized = resized.astype(np.float32) / 255.0
                
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(normalized, cv2.COLOR_BGR2RGB)
                
                frames.append(rgb_frame)
            
            frame_count += 1
        
        cap.release()
        
        if not frames:
            raise ValueError("No frames could be extracted from video")
        
        return {
            'frames': frames,
            'num_frames': len(frames),
            'frame_shape': frames[0].shape,
            'metadata': {
                'type': 'video',
                'fps': fps,
                'total_frames': total_frames,
                'sampled_frames': len(frames),
                'processed_size': self.target_size
            }
        }
    
    def apply_clahe(self, image):
        """
        Apply Contrast Limited Adaptive Histogram Equalization
        
        Args:
            image: Input image
            
        Returns:
            Enhanced image
        """
        # Convert to LAB color space
        lab = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Merge and convert back
        lab_enhanced = cv2.merge([l, a, b])
        rgb_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
        
        return rgb_enhanced.astype(np.float32) / 255.0
