import React, { useState } from 'react';
import axios from 'axios';
import { toast } from 'react-toastify';
import FileUpload from '../components/FileUpload';
import LoadingSpinner from '../components/LoadingSpinner';
import '../styles/UploadPage.css';

function UploadPage({ onPredictionSuccess }) {
  const [loading, setLoading] = useState(false);
  const [uploadedFile, setUploadedFile] = useState(null);

  const handleFileSelect = (file) => {
    setUploadedFile(file);
  };

  const handlePredict = async () => {
    if (!uploadedFile) {
      toast.error('Please select a file first');
      return;
    }

    const formData = new FormData();
    formData.append('file', uploadedFile);

    setLoading(true);
    try {
      const response = await axios.post(
        'http://localhost:5000/api/predict',
        formData,
        {
          headers: {
            'Content-Type': 'multipart/form-data',
          },
        }
      );

      toast.success('Prediction completed successfully!');
      onPredictionSuccess(response.data);
    } catch (error) {
      console.error('Prediction error:', error);
      toast.error(
        error.response?.data?.message || 'Error processing file. Please try again.'
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="upload-page">
      <div className="upload-container">
        <header className="upload-header">
          <h1>🏥 Cholesterol Prediction System</h1>
          <p>Upload your medical image or video for AI-powered analysis</p>
        </header>

        {loading ? (
          <LoadingSpinner />
        ) : (
          <>
            <FileUpload onFileSelect={handleFileSelect} />

            {uploadedFile && (
              <div className="file-info">
                <h3>Selected File</h3>
                <p>
                  <strong>Name:</strong> {uploadedFile.name}
                </p>
                <p>
                  <strong>Size:</strong>{' '}
                  {(uploadedFile.size / 1024 / 1024).toFixed(2)} MB
                </p>
              </div>
            )}

            <button
              className={`predict-btn ${!uploadedFile ? 'disabled' : ''}`}
              onClick={handlePredict}
              disabled={!uploadedFile || loading}
            >
              Start Prediction
            </button>
          </>
        )}
      </div>
    </div>
  );
}

export default UploadPage;
