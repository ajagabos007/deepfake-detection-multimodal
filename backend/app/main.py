from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException
)

from fastapi.responses import (
    JSONResponse,
    FileResponse,
    HTMLResponse
)

from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from pathlib import Path

import shutil
import uuid
import traceback
import time


from transformers import (
    Wav2Vec2Processor,
    Wav2Vec2ForSequenceClassification
)



# ============================================================
# LOCAL MODULES
# ============================================================

from .config import (
    AUDIO_MODEL_PATH,
    TEST_DATA_DIR,
    logger
)

from .audio_detection import predict_audio

from .image_detection import (
    detect_image_deepfake
)



# ============================================================
# GLOBAL MODELS
# ============================================================

IMAGE_MODEL_READY = False

AUDIO_MODEL = None

AUDIO_PROCESSOR = None



# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(

    title="Detectify AI",

    description=
    "Multimodal Deepfake Detection API",

    version="2.0.0"

)



# ============================================================
# PROJECT DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent


STATIC_DIR = BASE_DIR / "static"


TEMPLATE_DIR = BASE_DIR / "templates"


UPLOAD_DIR = Path(TEST_DATA_DIR)



UPLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True
)



# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(

    CORSMiddleware,

    allow_origins=[

        "http://localhost:8000",

        "http://127.0.0.1:8000",

        "*"

    ],

    allow_credentials=True,

    allow_methods=["*"],

    allow_headers=["*"]

)



# ============================================================
# STATIC FILE SERVING
# ============================================================

if STATIC_DIR.exists():

    app.mount(

        "/static",

        StaticFiles(
            directory=STATIC_DIR
        ),

        name="static"

    )

    logger.info(
        "Static files mounted"
    )


else:

    logger.warning(

        f"Static folder missing: {STATIC_DIR}"

    )



# ============================================================
# LOAD MODELS
# ============================================================

logger.info("=" * 60)

logger.info(
    "INITIALIZING DETECTIFY AI MODELS"
)

logger.info("=" * 60)



# ============================================================
# LOAD AUDIO MODEL
# ============================================================

try:

    logger.info(
        "Loading Wav2Vec2 model..."
    )


    AUDIO_PROCESSOR = (
        Wav2Vec2Processor
        .from_pretrained(
            AUDIO_MODEL_PATH
        )
    )


    AUDIO_MODEL = (
        Wav2Vec2ForSequenceClassification
        .from_pretrained(
            AUDIO_MODEL_PATH
        )
    )


    AUDIO_MODEL.eval()


    logger.info(
        "✓ Audio model loaded successfully"
    )


except Exception as error:


    logger.error(

        f"Audio model loading failed: {error}"

    )



# ============================================================
# LOAD IMAGE MODEL
# ============================================================

try:


    logger.info(
        "Initializing EfficientNetV2..."
    )


    # image_detection.py handles
    # actual model loading


    IMAGE_MODEL_READY = True


    logger.info(
        "✓ Image model ready"
    )


except Exception as error:


    logger.error(

        f"Image model initialization failed: {error}"

    )



logger.info("=" * 60)

logger.info(
    "MODEL INITIALIZATION COMPLETE"
)

logger.info("=" * 60)



# ============================================================
# CONSTANT INFORMATION
# ============================================================

API_VERSION = "2.0.0"


PROJECT_NAME = (
    "Multimodal Deepfake Detection System"
)


RESEARCHER = (
    "Malik Alfred Lasisi"
)


UNIVERSITY = (
    "Nasarawa State University, Keffi"
)

# ============================================================
# STARTUP EVENT
# ============================================================

@app.on_event("startup")
async def startup_event():

    logger.info("=" * 60)

    logger.info(
        "Detectify AI Backend Started"
    )

    logger.info("=" * 60)


    logger.info(
        f"Base Directory: {BASE_DIR}"
    )


    logger.info(
        f"Upload Directory: {UPLOAD_DIR}"
    )


    logger.info(
        f"Static Directory: {STATIC_DIR}"
    )


    logger.info(
        f"Audio Model Loaded: {AUDIO_MODEL is not None}"
    )


    logger.info(
        f"Image Model Ready: {IMAGE_MODEL_READY}"
    )


    logger.info(
        "API Ready"
    )



# ============================================================
# FRONTEND HOMEPAGE
# ============================================================

@app.get(
    "/",
    response_class=HTMLResponse
)
async def serve_frontend():

    index_file = (
        TEMPLATE_DIR / "index.html"
    )


    if index_file.exists():

        return HTMLResponse(

            content=index_file.read_text(
                encoding="utf-8"
            )

        )


    return HTMLResponse(

        content="""

        <html>

        <body>

        <h2>
        Detectify AI API Running
        </h2>

        <p>
        Frontend template not found.
        </p>

        </body>

        </html>

        """

    )



# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
async def health():

    return {


        "status":
        "online",


        "application":
        "Detectify AI",


        "version":
        API_VERSION,


        "models": {


            "image":
            IMAGE_MODEL_READY,


            "audio":
            AUDIO_MODEL is not None,


            "video":
            False

        },


        "supported_media":[

            "image",

            "audio"

        ]

    }




# ============================================================
# API INFORMATION
# ============================================================

@app.get("/api")
async def api_information():

    return {


        "application":
        PROJECT_NAME,


        "version":
        API_VERSION,


        "researcher":
        RESEARCHER,


        "university":
        UNIVERSITY,


        "description":

        "AI powered multimodal deepfake detection API",


        "endpoints":[


            "POST /predict/image",


            "POST /predict/audio",


            "GET /health",


            "GET /docs"


        ]

    }




# ============================================================
# SUPPORTED FILE TYPES
# ============================================================


IMAGE_EXTENSIONS = {

    ".jpg",

    ".jpeg",

    ".png",

    ".bmp",

    ".webp"

}



AUDIO_EXTENSIONS = {

    ".wav",

    ".mp3",

    ".flac",

    ".ogg",

    ".m4a"

}




# ============================================================
# SAVE UPLOADED FILE
# ============================================================

async def save_upload_file(
    file: UploadFile
):


    extension = (

        Path(file.filename)
        .suffix
        .lower()

    )


    filename = (

        f"{uuid.uuid4()}{extension}"

    )


    destination = (

        UPLOAD_DIR / filename

    )


    with open(
        destination,
        "wb"
    ) as buffer:


        shutil.copyfileobj(

            file.file,

            buffer

        )


    return destination




# ============================================================
# RESPONSE FORMATTER
# ============================================================

def create_detection_response(

    prediction,

    confidence,

    media_type,

    model,

    processing_time,

    filename

):


    confidence_value = float(

        str(confidence)
        .replace("%","")

    )


    if confidence_value >= 80:


        risk = "High"



    elif confidence_value >= 60:


        risk = "Medium"



    else:


        risk = "Low"



    return {


        "success":
        True,


        "type":
        media_type.lower(),


        "filename":
        filename,


        "result": {


            "prediction":
            prediction,


            "confidence":
            confidence,


            "media_type":
            media_type,


            "model":
            model,


            "risk_level":
            risk,


            "processing_time":
            f"{processing_time:.2f}s",


            "version":
            API_VERSION


        }

    }
# ============================================================
# IMAGE DEEPFAKE DETECTION
# ============================================================

@app.post("/predict/image")
async def predict_image(
    file: UploadFile = File(...)
):

    start_time = time.time()


    try:

        extension = (

            Path(file.filename)
            .suffix
            .lower()

        )


        if extension not in IMAGE_EXTENSIONS:

            raise HTTPException(

                status_code=400,

                detail="Unsupported image format"

            )


        file_path = await save_upload_file(
            file
        )


        logger.info(

            f"Image processing started: {file.filename}"

        )


        result = detect_image_deepfake(

            str(file_path)

        )


        processing_time = (

            time.time() - start_time

        )


        # Expected result from image_detection.py
        #
        # {
        #   prediction:"Fake",
        #   confidence:"98.35%"
        # }


        response = create_detection_response(

            prediction=result.get(
                "prediction",
                "Unknown"
            ),


            confidence=result.get(
                "confidence",
                "0%"
            ),


            media_type="Image",


            model="EfficientNetV2",


            processing_time=processing_time,


            filename=file.filename

        )


        return JSONResponse(

            content=response

        )



    except HTTPException:

        raise



    except Exception as error:


        logger.error(

            traceback.format_exc()

        )


        return JSONResponse(

            status_code=500,


            content={


                "success":False,


                "error":str(error)

            }

        )

# ============================================================
# AUDIO DEEPFAKE DETECTION
# ============================================================

@app.post("/predict/audio")
async def predict_audio_endpoint(
    file: UploadFile = File(...)
):

    start_time = time.time()

    try:

        extension = (
            Path(file.filename)
            .suffix
            .lower()
        )

        if extension not in AUDIO_EXTENSIONS:

            raise HTTPException(
                status_code=400,
                detail="Unsupported audio format"
            )

        if AUDIO_MODEL is None or AUDIO_PROCESSOR is None:

            raise RuntimeError(
                "Audio model unavailable"
            )

        file_path = await save_upload_file(
            file
        )

        logger.info(
            f"Audio processing started: {file.filename}"
        )

        # -------------------------------------------------------
        # predict_audio now returns a dictionary
        # -------------------------------------------------------

        result = predict_audio(
            str(file_path),
            AUDIO_MODEL,
            AUDIO_PROCESSOR
        )

        processing_time = (
            time.time() - start_time
        )

        response = create_detection_response(

            prediction=result.get(
                "prediction",
                "Unknown"
            ),

            confidence=result.get(
                "confidence",
                "0%"
            ),

            media_type="Audio",

            model="Wav2Vec2",

            processing_time=processing_time,

            filename=file.filename

        )

        return JSONResponse(
            content=response
        )

    except HTTPException:

        raise

    except Exception:

        logger.error(
            traceback.format_exc()
        )

        return JSONResponse(

            status_code=500,

            content={

                "success": False,

                "error": traceback.format_exc()

            }

        )

        return JSONResponse(

            status_code=500,


            content={


                "success":False,


                "error":str(error)

            }

        )
# ============================================================
# FILE CLEANUP
# ============================================================

@app.delete("/cleanup/{filename}")
async def cleanup_file(
    filename: str
):

    try:

        file_path = (

            UPLOAD_DIR / filename

        )


        if file_path.exists():


            file_path.unlink()


            return {


                "success":
                True,


                "message":
                "File deleted successfully"

            }



        return {


            "success":
            False,


            "message":
            "File not found"

        }



    except Exception as error:


        logger.error(

            traceback.format_exc()

        )


        return JSONResponse(

            status_code=500,


            content={


                "success":
                False,


                "error":
                str(error)

            }

        )





# ============================================================
# FAVICON
# ============================================================

@app.get("/favicon.ico")
async def favicon():


    favicon_path = (

        STATIC_DIR / "favicon.ico"

    )


    if favicon_path.exists():


        return FileResponse(

            favicon_path

        )


    return JSONResponse(

        content={


            "message":
            "favicon unavailable"

        }

    )





# ============================================================
# OPTIONAL DEBUG ENDPOINT
# ============================================================

@app.get("/models")
async def model_status():

    return {


        "image_model":

        {

            "name":
            "EfficientNetV2",

            "status":
            "loaded"
            if IMAGE_MODEL_READY
            else "failed"

        },


        "audio_model":

        {

            "name":
            "Wav2Vec2",

            "status":
            "loaded"
            if AUDIO_MODEL
            else "failed"

        },


        "video_model":

        {

            "name":
            "Not Implemented",

            "status":
            "development"

        }


    }



# ============================================================
# APPLICATION END
# ============================================================

logger.info(

    "Detectify AI main.py loaded successfully"

)