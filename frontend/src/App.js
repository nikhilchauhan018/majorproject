import React, { useState } from 'react';
import { ToastContainer } from 'react-toastify';
import 'react-toastify/dist/ReactToastify.css';
import UploadPage from './pages/UploadPage';
import ResultPage from './pages/ResultPage';

function App() {
  const [showResults, setShowResults] = useState(false);
  const [results, setResults] = useState(null);

  const handlePredictionSuccess = (result) => {
    setResults(result);
    setShowResults(true);
  };

  const handleBackToUpload = () => {
    setShowResults(false);
    setResults(null);
  };

  return (
    <div className="app">
      <ToastContainer
        position="top-right"
        autoClose={5000}
        hideProgressBar={false}
        newestOnTop={false}
        closeOnClick
        rtl={false}
        pauseOnFocusLoss
        draggable
        pauseOnHover
      />
      
      {!showResults ? (
        <UploadPage onPredictionSuccess={handlePredictionSuccess} />
      ) : (
        <ResultPage results={results} onBack={handleBackToUpload} />
      )}
    </div>
  );
}

export default App;
