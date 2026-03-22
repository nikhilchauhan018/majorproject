import React, { useState } from 'react';
import { toast } from 'react-toastify';
import '../styles/FileUpload.css';

function FileUpload({ onFileSelect }) {
  const [isDragActive, setIsDragActive] = useState(false);

  const ALLOWED_EXTENSIONS = ['jpg', 'jpeg', 'png', 'bmp', 'tiff', 'mp4', 'avi', 'mov', 'mkv'];

  const isValidFile = (file) => {
    const ext = file.name.split('.').pop().toLowerCase();
    return ALLOWED_EXTENSIONS.includes(ext);
  };

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setIsDragActive(true);
    } else if (e.type === 'dragleave') {
      setIsDragActive(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragActive(false);

    const files = e.dataTransfer.files;
    if (files && files.length > 0) {
      const file = files[0];
      if (isValidFile(file)) {
        onFileSelect(file);
      } else {
        toast.error('Unsupported file type. Please upload an image or video.');
      }
    }
  };

  const handleFileInput = (e) => {
    const files = e.target.files;
    if (files && files.length > 0) {
      const file = files[0];
      if (isValidFile(file)) {
        onFileSelect(file);
      } else {
        toast.error('Unsupported file type. Please upload an image or video.');
      }
    }
  };

  return (
    <div className="file-upload">
      <div
        className={`dropzone ${isDragActive ? 'active' : ''}`}
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
      >
        <input
          type="file"
          id="file-input"
          className="file-input"
          accept="image/*,video/*"
          onChange={handleFileInput}
        />
        <label htmlFor="file-input" className="upload-content">
          <div className="upload-icon">📁</div>
          <h3>Drop your file here</h3>
          <p>or click to select a file</p>
          <p className="supported-formats">
            Supported: Images (JPG, PNG, BMP) & Videos (MP4, AVI, MOV)
          </p>
        </label>
      </div>
    </div>
  );
}

export default FileUpload;
