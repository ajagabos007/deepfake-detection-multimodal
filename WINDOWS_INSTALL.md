# Windows Installation Guide (Zip File Source)

This guide assumes you have received the project source code as a `.zip` file. Follow these steps to set up and run the Multimodal Deepfake Detection System on Windows 10/11.

## Step 1: Install Python

If you do not have Python installed:

1.  Go to the [Python Downloads for Windows](https://www.python.org/downloads/windows/).
2.  Download the latest installer for **Python 3.10** or newer (e.g., Python 3.11.x).
3.  **IMPORTANT**: Run the installer and check the box **"Add python.exe to PATH"** at the bottom of the first screen.
4.  Click **"Install Now"** and wait for it to finish.

## Step 2: Extract the Project

1.  Locate the `.zip` file you received (e.g., `Multimodal-Deepfake-Detection.zip`).
2.  Right-click the file and select **"Extract All..."**.
3.  Choose a destination folder (e.g., `C:\Users\YourName\Documents\Multimodal-Deepfake-Detection`) and click **Extract**.

## Step 3: Verify Model Files

*Note: Since you are using a zip file, the large AI model files might be missing or incomplete if they weren't explicitly included in the zip package.*

1.  Go to the extracted folder: `backend\models\image_model\`
2.  Check the file `EfficientnetV2_model.pth`.
    *   **Correct Size**: ~474 MB.
    *   **Incorrect Size**: ~1 KB (This is a Git LFS pointer).
3.  **If the file is small (1 KB)**: You must manually download the model file from the project repository or ask the sender to provide the full model file.
    *   Place the full `EfficientnetV2_model.pth` file into `backend\models\image_model\`.
    *   Ensure the `backend\models\audio_model\` folder also contains the necessary Wav2Vec2 files.

## Step 4: Setup Environment

1.  Press the `Windows Key` and type **PowerShell** or **Command Prompt**. Open it.
2.  Navigate to the project folder. Type `cd` followed by the path to the `backend` folder.
    *   Example:
        ```cmd
        cd C:\Users\YourName\Documents\Multimodal-Deepfake-Detection\backend
        ```
3.  Create a virtual environment (this isolates the project dependencies):
    ```cmd
    python -m venv venv
    ```
4.  Activate the environment:
    ```cmd
    venv\Scripts\activate
    ```
    *   *You should see `(venv)` appear at the start of your command line.*

## Step 5: Install Dependencies

With the virtual environment activated `(venv)`, run:

```cmd
pip install -r requirements.txt
```

*Note: This may take a few minutes as it downloads Torch and other machine learning libraries.*

## Step 6: Run the Application

1.  Start the server by running:
    ```cmd
    uvicorn app.main:app --reload
    ```
    or 
    ```cmd
    python -m uvicorn app.main:app --reload
    ```
2.  You should see output indicating the server is running, such as:
    ```
    INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
    ```

## Step 7: Use the App

1.  Open your web browser (Chrome, Edge, Firefox).
2.  Go to: [http://localhost:8000](http://localhost:8000)
3.  You can now upload images or audio files to test the detection system.
