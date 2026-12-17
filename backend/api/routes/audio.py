from fastapi import APIRouter, UploadFile, File, HTTPException
import tempfile
import shutil
import os
import time

from models.audio_model.inference import predict_audio


router = APIRouter(
    prefix="/predict",
    tags=["Audio Detection"]
)


@router.post("/audio")
async def predict(
    upload: UploadFile = File(...)
):
    """
    Upload an audio file and predict
    whether it is REAL or FAKE.
    """

    if not upload.filename:

        raise HTTPException(
            status_code=400,
            detail="No file uploaded."
        )


    allowed_extensions = [

        ".wav",
        ".mp3",
        ".flac",
        ".ogg",
        ".m4a"

    ]


    extension = os.path.splitext(
        upload.filename
    )[1].lower()


    if extension not in allowed_extensions:

        raise HTTPException(

            status_code=400,

            detail="Unsupported audio format."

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


        print("\n============================================================")
        print("Uploaded filename :", upload.filename)
        print("Temporary file    :", temp_path)
        print("File size (bytes) :", os.path.getsize(temp_path))
        print("============================================================")


        start_time = time.perf_counter()

        result = predict_audio(temp_path)

        processing_time = round(
            time.perf_counter() - start_time,
            3
        )


        result["saved_file_path"] = upload.filename

        result["media_type"] = "Audio"

        result["model"] = "Wav2Vec2"

        result["processing_time"] = f"{processing_time} sec"

        confidence = float(
            result["confidence"].replace("%", "")
        )

        if confidence >= 95:

            risk = "Very Low"

        elif confidence >= 85:

            risk = "Low"

        elif confidence >= 70:

            risk = "Medium"

        else:

            risk = "High"

        result["risk_level"] = risk

        result["version"] = "1.0.0"


        return result


    except Exception as e:

        raise HTTPException(

            status_code=500,

            detail=str(e)

        )


    finally:

        if temp_path and os.path.exists(temp_path):

            os.remove(temp_path)