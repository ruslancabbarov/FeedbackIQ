
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import FastAPI, UploadFile, File, HTTPException
from starlette.concurrency import run_in_threadpool

from app.services.report_generator import generate_report_from_file


# ============================================================
# CONFIGURATION
# ============================================================

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
CHUNK_SIZE = 1024 * 1024  # 1 MB

SUPPORTED_EXTENSIONS = {".csv", ".xlsx"}

logger = logging.getLogger(__name__)


# ============================================================
# APPLICATION
# ============================================================

app = FastAPI(
    title="FeedbackIQ API",
    description="AI-Powered Customer Feedback Intelligence Platform",
    version="1.0.0"
)


# ============================================================
# HEALTH ENDPOINTS
# ============================================================

@app.get("/")
def home():
    return {
        "message": "Welcome to FeedbackIQ API",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# ============================================================
# FILE ANALYSIS ENDPOINT
# ============================================================

@app.post("/analyze/file")
async def analyze_file(file: UploadFile = File(...)):

    # 1. Validate filename
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required."
        )

    extension = Path(file.filename).suffix.lower()

    # 2. Validate file extension
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only CSV and XLSX files are supported."
        )

    temp_path = None

    try:
        # 3. Create temporary file
        with NamedTemporaryFile(
            delete=False,
            suffix=extension
        ) as temp_file:

            temp_path = temp_file.name
            total_size = 0

            # 4. Read file in chunks to enforce upload limit
            while True:

                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File is too large. Maximum allowed size is 10 MB."
                    )

                temp_file.write(chunk)

        # 5. Reject empty files
        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # 6. Generate report without blocking the async event loop
        report = await run_in_threadpool(
            generate_report_from_file,
            temp_path
        )

        # 7. Return analysis result
        logger.info(
            "File successfully analyzed: %s (%s bytes)",
            file.filename,
            total_size
        )

        return {
            "status": "success",
            "filename": file.filename,
            "report": report
        }

    except HTTPException:
        raise

    except ValueError as error:
        logger.warning(
            "File validation failed for %s: %s",
            file.filename,
            error
        )

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        logger.exception(
            "Unexpected error while processing file: %s",
            file.filename
        )

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the file."
        )

    finally:
        # 8. Close uploaded file
        try:
            await file.close()
        except Exception:
            logger.warning(
                "Could not close uploaded file: %s",
                file.filename
            )

        # 9. Remove temporary file
        if temp_path:
            try:
                Path(temp_path).unlink(missing_ok=True)
            except OSError:
                logger.exception(
                    "Could not delete temporary file."
                )
