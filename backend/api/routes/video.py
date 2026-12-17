from fastapi import APIRouter, UploadFile, File, HTTPException
import tempfile
import shutil
import os


router = APIRouter(
    prefix="/predict",
    tags=["Video Detection"]
)


@router.post("/video")
async def predict(
    upload: UploadFile = File(...)
):
    """
    Upload a video and perform deepfake detection.

    Placeholder implementation.
    Replace the prediction section with the actual
    video inference model later.
    """

    if not upload.filename:

        raise HTTPException(
            status_code=400,
            detail="No file uploaded."
        )

    allowed_extensions = [

        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".webm"

    ]

    extension = os.path.splitext(
        upload.filename
    )[1].lower()

    if extension not in allowed_extensions:

        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp:

            shutil.copyfileobj(
                upload.file,
                temp
            )

            temp_path = temp.name

        print("\n" + "=" * 60)
        print("Uploaded filename :", upload.filename)
        print("Temporary file    :", temp_path)
        print("File size (bytes) :", os.path.getsize(temp_path))
        print("=" * 60)

        # --------------------------------------------------
        # Placeholder prediction
        # Replace this block with your video inference later.
        # --------------------------------------------------

        result = {
            "prediction": "COMING SOON",
            "confidence": "0.00%"
        }

        result["saved_file_path"] = upload.filename

        return result

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        if temp_path and os.path.exists(temp_path):

            os.remove(temp_path)