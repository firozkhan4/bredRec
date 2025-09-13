import fs from "fs";
import process from "process";
import express from "express";
import cors from "cors";
import multer from "multer";
import path from "path";
import { fileURLToPath } from "url";
// Corrected import: The official library is @google/generative-ai
import { GoogleGenerativeAI } from "@google/generative-ai";

// Use fileURLToPath and path.dirname to get the equivalent of __dirname in ES modules
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// Define the directory for file uploads
const UPLOAD_DIR = path.join(__dirname, "uploads");
// Create the uploads directory if it doesn't exist
if (!fs.existsSync(UPLOAD_DIR)) fs.mkdirSync(UPLOAD_DIR);

// Use a fallback for the API key in case the environment variable isn't set
const GOOGLE_API_KEY = process.env.GOOGLE_API_KEY || "";
if (!GOOGLE_API_KEY) {
  console.error("GOOGLE_API_KEY environment variable is not set.");
  process.exit(1);
}

// Initialize the Express app, multer for file uploads, and the GenAI client
const app = express();
const upload = multer({ dest: UPLOAD_DIR });
// Corrected client instantiation: The API key is now passed directly
const ai = new GoogleGenerativeAI(GOOGLE_API_KEY);

// Configure middleware
app.use(cors());
app.use(express.static(UPLOAD_DIR));
app.use(express.json());

/**
 * Reads an image file and converts it into a format suitable for the Gemini API.
 * The API expects a base64-encoded string along with the MIME type for
 * inline image data. This is the correct way to handle real-time image analysis.
 * @param {string} filepath The path to the image file.
 * @returns {{inlineData: {mimeType: string, data: string}}} The inline image data object.
 */
function fileToGenerativePart(filepath) {
  const fileBytes = fs.readFileSync(filepath);
  // Get the MIME type from the file extension
  const mimeType = path.extname(filepath) === ".png" ? "image/png" : "image/jpeg";
  return {
    inlineData: {
      data: fileBytes.toString("base64"),
      mimeType
    },
  };
}

/**
 * Analyzes an image using the Gemini API and a given prompt.
 * @param {string} filepath The path to the image file to analyze.
 * @returns {Promise<string>} The analysis result as a string.
 */
async function analyzeImage(filepath) {
  // Select the correct model for vision tasks
  const model = ai.getGenerativeModel({ model: "gemini-2.5-flash-preview-05-20" });

  try {
    const imagePart = fileToGenerativePart(filepath);
    const prompt = `
You are an AI trained to recognize visual categories.
Task: Look at the provided image and identify ONLY if it is:
- An animal (respond with the specific species or breed).
- A planet (respond with the planet name).
If the image is neither an animal nor a planet, respond with: "Not an animal or planet".
Give a short, factual answer only.
`;

    // The payload for the API must contain both the text and the image parts.
    const result = await model.generateContent([prompt, imagePart]);
    const response = result.response;

    // Access the correct candidate at index 0
    return response.candidates[0].content.parts[0].text;
  } catch (error) {
    console.error("Error generating content:", error);
    throw new Error("Failed to analyze image with Gemini API.");
  }
}

app.post("/upload", upload.single("file"), async (req, res) => {
  const file = req.file;

  if (!file) {
    return res.status(400).send("No file uploaded.");
  }

  try {
    const analysis = await analyzeImage(file.path);

    console.log("Gemini output:", analysis);
    res.json({ result: analysis });
  } catch (err) {
    console.error("Error during upload or analysis:", err);
    res.status(500).send("Failed to analyze image.");
  } finally {
    // IMPORTANT: Clean up the uploaded file to prevent disk space issues
    fs.unlink(file.path, (err) => {
      if (err) {
        console.error("Failed to delete the temporary file:", err);
      }
    });
  }
});

// Start the server
const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`🚀 Server started on http://localhost:${PORT}`);
});
