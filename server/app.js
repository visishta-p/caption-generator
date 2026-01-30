const express = require('express');
const multer = require('multer');
const cors = require('cors');
const axios = require('axios');
const path = require('path');
const fs = require('fs');

const app = express();
const PORT = process.env.PORT || 5001;

// Enable CORS
app.use(cors());
app.use(express.json());

// Configure multer for file uploads (store in memory)
const storage = multer.memoryStorage();
const upload = multer({ storage });

// API route to handle image upload and caption prediction
app.post('/api/predict', upload.single('image'), async (req, res) => {
  if (!req.file) {
    return res.status(400).json({ error: 'No image uploaded' });
  }

  try {
    // Forward the image to the Flask API
    const flaskResponse = await axios.post('http://localhost:5002/predict', req.file.buffer, {
      headers: {
        'Content-Type': 'application/octet-stream'
      },
      responseType: 'json'
    });
    // Return the caption from Flask API
    res.json({ caption: flaskResponse.data.caption });
  } catch (error) {
    console.error('Error in Node API:', error);
    res.status(500).json({ error: 'Error generating caption' });
  }
});

app.get('/', (req, res) => {
  res.send('Node.js API for Image Caption Generator is running.');
});

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
});
