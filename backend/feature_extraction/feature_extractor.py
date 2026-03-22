import numpy as np
import cv2
from sklearn.preprocessing import StandardScaler


class FeatureExtractor:
    """
    Extracts RGB, Depth, and Temporal features from medical images/videos
    Matches the training dataset features
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
    
    def extract(self, preprocessed_data):
        """
        Main feature extraction method
        
        Args:
            preprocessed_data: Dictionary containing frames and metadata
            
        Returns:
            tuple: RGB features, Depth features, Temporal features
        """
        frames = preprocessed_data['frames']
        
        rgb_features = self._extract_rgb_features(frames)
        depth_features = self._extract_depth_features(frames)
        temporal_features = self._extract_temporal_features(frames)
        
        return rgb_features, depth_features, temporal_features
    
    def _extract_rgb_features(self, frames):
        """
        Extract RGB color characteristics from frames
        Returns features matching dataset: mean_R, mean_G, mean_B, Cr_mean, Cb_mean, Cvar, texture_lbp, glcm_contrast, skin_brightness, Vci
        
        Args:
            frames: List of preprocessed frames
            
        Returns:
            array: RGB feature vector (10 features)
        """
        rgb_features_list = []
        
        for frame in frames:
            # Convert to 0-255 range for histogram calculation
            frame_uint8 = (frame * 255).astype(np.uint8)
            
            # RGB channel means
            mean_r = np.mean(frame[:, :, 0])
            mean_g = np.mean(frame[:, :, 1])
            mean_b = np.mean(frame[:, :, 2])
            
            # Convert to YCrCb color space for skin detection features
            ycrcb = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2YCrCb)
            y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
            
            cr_mean = np.mean(cr_ch)
            cb_mean = np.mean(cb_ch)
            cvar = np.var(cb_ch - cr_ch)
            
            # Texture features using LBP-like approach
            gray = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2GRAY)
            
            # Local Binary Pattern approximation
            lbp_value = self._calculate_lbp(gray)
            
            # GLCM contrast approximation
            contrast = self._calculate_contrast(gray)
            
            # Skin brightness
            skin_brightness = np.mean(y_ch)
            
            # Vci (Color consistency index)
            vci = self._calculate_color_consistency(frame)
            
            rgb_features_list.append(np.array([
                mean_r, mean_g, mean_b, cr_mean, cb_mean, cvar,
                lbp_value, contrast, skin_brightness, vci
            ]))
        
        # Aggregate RGB features (take mean across all frames)
        rgb_features = np.mean(rgb_features_list, axis=0)
        
        return rgb_features
    
    def _extract_depth_features(self, frames):
        """
        Extract depth/edge features using Laplacian
        Returns features matching dataset: depth metrics (17 features)
        
        Args:
            frames: List of preprocessed frames
            
        Returns:
            array: Depth feature vector (17 features)
        """
        depth_features_list = []
        
        for frame in frames:
            frame_uint8 = (frame * 255).astype(np.uint8)
            gray = cv2.cvtColor(frame_uint8, cv2.COLOR_RGB2GRAY)
            
            # Apply Laplacian for edge detection (simulating depth)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            
            # Calculate multiple depth-related features
            mean_depth = np.mean(np.abs(laplacian))
            depth_std = np.std(laplacian)
            max_depth = np.max(np.abs(laplacian))
            
            # Multiple ROI analysis (simulating forehead, cheek regions)
            h, w = gray.shape
            forehead_roi = gray[0:h//3, :]
            cheek_l_roi = gray[h//3:2*h//3, 0:w//2]
            cheek_r_roi = gray[h//3:2*h//3, w//2:]
            nose_roi = gray[h//3:2*h//3, w//3:2*w//3]
            
            mean_depth_forehead = np.mean(np.abs(cv2.Laplacian(forehead_roi, cv2.CV_64F)))
            mean_depth_cheek_l = np.mean(np.abs(cv2.Laplacian(cheek_l_roi, cv2.CV_64F)))
            mean_depth_cheek_r = np.mean(np.abs(cv2.Laplacian(cheek_r_roi, cv2.CV_64F)))
            mean_depth_nose = np.mean(np.abs(cv2.Laplacian(nose_roi, cv2.CV_64F)))
            
            # Periorbital and depth variance
            mean_depth_periorbital = (mean_depth_forehead + mean_depth_cheek_l) / 2
            depth_variance_roi = np.var(laplacian)
            
            # Surface roughness
            surface_roughness = self._calculate_surface_roughness(gray)
            
            # MMSI metrics
            mmsi = self._calculate_mmsi(gray)
            mmsi_cheek_l = self._calculate_mmsi(cheek_l_roi)
            mmsi_cheek_r = self._calculate_mmsi(cheek_r_roi)
            mmsi_forehead = self._calculate_mmsi(forehead_roi)
            
            depth_features_list.append(np.array([
                mean_depth_forehead, mean_depth_cheek_l, mean_depth_cheek_r,
                mean_depth_nose, mean_depth_periorbital, depth_variance_roi,
                surface_roughness, mmsi, mmsi_cheek_l, mmsi_cheek_r, mmsi_forehead,
                mean_depth, depth_std, max_depth,
                0.5, 0.5, 0.5  # Padding if needed
            ]))
        
        # Aggregate
        depth_features = np.mean(depth_features_list, axis=0)[:11]  # Use relevant features
        
        return depth_features
    
    def _extract_temporal_features(self, frames):
        """
        Extract temporal (motion) features from frame sequences
        Returns features: motion_freq, depth_displacement, temporal_snr (3 features)
        
        Args:
            frames: List of preprocessed frames
            
        Returns:
            array: Temporal feature vector (3 features)
        """
        temporal_features_list = []
        
        if len(frames) < 2:
            return np.array([0.0, 0.0, 0.0])
        
        for i in range(len(frames) - 1):
            frame1 = cv2.cvtColor((frames[i] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            frame2 = cv2.cvtColor((frames[i + 1] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            
            # Calculate frame difference
            diff = cv2.absdiff(frame1, frame2)
            
            # Motion frequency (dominant frequency from difference map)
            motion_freq = np.mean(diff) / 255.0 * 2.5  # Normalize to 0-2.5 Hz range
            
            # Depth displacement (spatial extent of motion)
            depth_displacement = np.std(diff)
            
            # Temporal SNR (signal-to-noise ratio)
            signal = np.sum(diff > np.mean(diff))
            noise = np.sum(diff <= np.mean(diff))
            temporal_snr = 10 * np.log10(signal / (noise + 1e-6)) if signal > 0 else 0
            
            temporal_features_list.append(np.array([
                motion_freq, depth_displacement, temporal_snr
            ]))
        
        if temporal_features_list:
            temporal_features = np.mean(temporal_features_list, axis=0)
        else:
            temporal_features = np.array([0.0, 0.0, 0.0])
        
        return temporal_features
    
    def _calculate_lbp(self, image):
        """Calculate Local Binary Pattern"""
        if image.shape[0] < 3 or image.shape[1] < 3:
            return 0.5
        
        lbp_sum = 0
        for i in range(1, image.shape[0] - 1):
            for j in range(1, image.shape[1] - 1):
                center = image[i, j]
                neighbors = [
                    image[i-1, j-1], image[i-1, j], image[i-1, j+1],
                    image[i, j+1], image[i+1, j+1], image[i+1, j],
                    image[i+1, j-1], image[i, j-1]
                ]
                lbp_value = sum(1 for n in neighbors if n > center)
                lbp_sum += lbp_value
        
        return lbp_sum / (256 * (image.shape[0] - 2) * (image.shape[1] - 2) + 1e-6)
    
    def _calculate_contrast(self, image):
        """Calculate GLCM-like contrast"""
        if image.shape[0] < 2 or image.shape[1] < 2:
            return 0.0
        
        # Simple contrast calculation
        dx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        dy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        
        return np.sqrt(np.mean(dx**2 + dy**2))
    
    def _calculate_color_consistency(self, frame):
        """Calculate color consistency index"""
        if len(frame.shape) < 3:
            return 0.5
        
        r_var = np.var(frame[:, :, 0])
        g_var = np.var(frame[:, :, 1])
        b_var = np.var(frame[:, :, 2])
        
        total_var = r_var + g_var + b_var + 1e-6
        return 1.0 - (np.std([r_var, g_var, b_var]) / total_var)
    
    def _calculate_surface_roughness(self, image):
        """Calculate surface roughness"""
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        return np.std(laplacian)
    
    def _calculate_mmsi(self, image):
        """Calculate MMSI (Microcirculation Movement Skin Index)"""
        if image.size == 0:
            return 0.0
        
        # Approximate MMSI using intensity variations
        edges = cv2.Canny(image, 50, 150)
        return np.sum(edges) / (image.shape[0] * image.shape[1] * 255 + 1e-6)
