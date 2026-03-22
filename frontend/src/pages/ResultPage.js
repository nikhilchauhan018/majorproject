import React from 'react';
import { Line, Doughnut } from 'react-chartjs-2';
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
  ArcElement,
} from 'chart.js';
import '../styles/ResultPage.css';

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
  ArcElement
);

function ResultPage({ results, onBack }) {
  const cholesterolLevel = results?.cholesterol_level || 0;
  const riskLevel = results?.risk_level || 'Unknown';
  const confidence = (results?.confidence * 100).toFixed(2);

  const getRiskColor = (level) => {
    switch (level) {
      case 'Low':
        return '#10b981';
      case 'Medium':
        return '#f59e0b';
      case 'High':
        return '#ef4444';
      default:
        return '#6b7280';
    }
  };

  const lineChartData = {
    labels: ['Week 1', 'Week 2', 'Week 3', 'Week 4', 'Current'],
    datasets: [
      {
        label: 'Cholesterol Level (mg/dL)',
        data: [220, 215, 210, 205, cholesterolLevel],
        borderColor: getRiskColor(riskLevel),
        backgroundColor: 'rgba(127, 107, 234, 0.1)',
        tension: 0.4,
        fill: true,
      },
    ],
  };

  const doughnutData = {
    labels: ['Confidence', 'Uncertainty'],
    datasets: [
      {
        data: [confidence, (100 - confidence).toFixed(2)],
        backgroundColor: [
          'rgba(16, 185, 129, 0.8)',
          'rgba(107, 114, 128, 0.2)',
        ],
        borderColor: ['#10b981', '#d1d5db'],
        borderWidth: 2,
      },
    ],
  };

  return (
    <div className="result-page">
      <div className="result-container">
        <header className="result-header">
          <h1>Prediction Results</h1>
          <p>Your cholesterol analysis is complete</p>
        </header>

        <div className="results-grid">
          {/* Cholesterol Level Card */}
          <div className="result-card cholesterol-card">
            <h3>Cholesterol Level</h3>
            <div className="value" style={{ color: getRiskColor(riskLevel) }}>
              {cholesterolLevel} mg/dL
            </div>
            <p className="label">Total Cholesterol</p>
          </div>

          {/* Risk Level Card */}
          <div className="result-card risk-card">
            <h3>Risk Assessment</h3>
            <div
              className="value risk-badge"
              style={{ backgroundColor: getRiskColor(riskLevel) }}
            >
              {riskLevel}
            </div>
            <p className="label">Risk Level</p>
          </div>

         
          {/* <div className="result-card confidence-card">
            <h3>Model Confidence</h3>
            <div className="value">{confidence}%</div>
            <p className="label">Prediction Accuracy</p>
          </div> */}
        </div>

        <div className="charts-grid">
          {/* Line Chart */}
          <div className="chart-container">
            <h3>Trend Analysis</h3>
            <Line data={lineChartData} options={{ responsive: true }} />
          </div>

          {/* Doughnut Chart */}
          <div className="chart-container">
            <h3>Confidence Score</h3>
            <Doughnut data={doughnutData} options={{ responsive: true }} />
          </div>
        </div>

        {/* Recommendations */}
        <div className="recommendations">
          <h3>📋 Recommendations</h3>
          <ul>
            {results?.recommendations && results.recommendations.length > 0 ? (
              results.recommendations.map((rec, idx) => (
                <li key={idx}>{rec}</li>
              ))
            ) : (
              <>
                {riskLevel === 'High' && (
                  <>
                    <li>🚨 Consult with a cardiologist immediately</li>
                    <li>💊 Consider medication if not already prescribed</li>
                    <li>🥗 Implement strict dietary changes</li>
                    <li>🏃 Increase physical activity to 150+ minutes per week</li>
                  </>
                )}
                {riskLevel === 'Medium' && (
                  <>
                    <li>📋 Schedule a follow-up appointment with your doctor</li>
                    <li>🥗 Increase dietary fiber intake</li>
                    <li>🥩 Reduce saturated fat consumption</li>
                    <li>🏃 Engage in regular exercise (30 mins, 5 days/week)</li>
                  </>
                )}
                {riskLevel === 'Low' && (
                  <>
                    <li>✅ Maintain current lifestyle habits</li>
                    <li>🏃 Continue regular exercise routine</li>
                    <li>⏰ Monitor cholesterol levels annually</li>
                    <li>🥗 Maintain a balanced diet</li>
                  </>
                )}
              </>
            )}
          </ul>
        </div>

        {/* Analysis Details */}
        <div className="analysis-details">
          <h3>Analysis Details</h3>
          <div className="details-grid">
            <div className="detail-item">
              <span className="label">RGB Features</span>
              <span className="value">{results?.rgb_features?.toFixed(2) || 'N/A'}</span>
            </div>
            <div className="detail-item">
              <span className="label">Depth Features</span>
              <span className="value">{results?.depth_features?.toFixed(2) || 'N/A'}</span>
            </div>
            <div className="detail-item">
              <span className="label">Temporal Features</span>
              <span className="value">{results?.temporal_features?.toFixed(2) || 'N/A'}</span>
            </div>
            <div className="detail-item">
              <span className="label">Analysis Time</span>
              <span className="value">{results?.processing_time?.toFixed(2) || 'N/A'}s</span>
            </div>
          </div>
        </div>

        <div className="action-buttons">
          <button className="back-btn" onClick={onBack}>
            ← Back to Upload
          </button>
          <button className="download-btn">
            📥 Download Report
          </button>
        </div>
      </div>
    </div>
  );
}

export default ResultPage;
