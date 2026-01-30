// frontend/src/Upload.jsx
import React, { useState } from 'react';

function Upload() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [caption, setCaption] = useState('');
  const [loading, setLoading] = useState(false);

  const handleFileChange = (e) => {
    setSelectedFile(e.target.files[0]);
  };

  const handleUpload = async () => {
    if (!selectedFile) return;
    setLoading(true);
    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      // Note: Make sure the URL matches your Flask server port.
      const response = await fetch('http://localhost:8002/generateCaption', {
        method: 'POST',
        body: formData,
      });
      const data = await response.json();
      setCaption(data.caption);
    } catch (error) {
      console.error("Error generating caption:", error);
    }
    setLoading(false);
  };

  return (
    <div style={{ textAlign: 'center', marginTop: '50px' }}>
      <h1>Image Caption Generator</h1>
      <input type="file" onChange={handleFileChange} accept="image/*" />
      <button onClick={handleUpload} disabled={loading} style={{ marginLeft: '10px' }}>
        {loading ? 'Generating...' : 'Generate Caption'}
      </button>
      {caption && (
        <div style={{ marginTop: '20px', fontStyle: 'italic' }}>
          <p>“{caption}”</p>
        </div>
      )}
    </div>
  );
}

export default Upload;
