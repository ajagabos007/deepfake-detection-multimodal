document.addEventListener("DOMContentLoaded", () => {

    /*==================================================
        CONFIGURATION
    ==================================================*/

    const BACKEND_BASE_URL = "http://127.0.0.1:8000";

    const MAX_FILE_SIZE = 20 * 1024 * 1024;

    const IMAGE_TYPES = [
        "image/jpeg",
        "image/jpg",
        "image/png"
    ];

    const AUDIO_TYPES = [
        "audio/mpeg",
        "audio/mp3",
        "audio/wav",
        "audio/x-wav"
    ];

    const SUPPORTED_TYPES = [
        ...IMAGE_TYPES,
        ...AUDIO_TYPES
    ];


    /*==================================================
        GLOBAL VARIABLES
    ==================================================*/

    let selectedFile = null;

    let lastAnalysisResult = null;

    let isAnalyzing = false;


    /*==================================================
        DOM ELEMENTS
    ==================================================*/

    // Navigation

    const navbar = document.querySelector(".navbar");

    const mobileMenuBtn = document.querySelector(".mobile-menu-btn");

    const navLinksContainer = document.querySelector(".nav-links-container");


    // Upload

    const uploadArea = document.getElementById("upload-area");

    const fileInput = document.getElementById("file-input");

    const selectFileBtn = document.querySelector(".select-file-btn");

    const fileInfo = document.getElementById("file-info");

    const fileName = document.getElementById("file-name");

    const fileMeta = document.getElementById("file-meta");

    const detectBtn = document.querySelector(".detect-btn");

    const removeFileBtn = document.querySelector(".remove-file-btn");


    // Results

    const analysisResults = document.getElementById("analysis-results");

    const resultsContainer = document.getElementById("results-container");

    const resultActions = document.getElementById("result-actions");

    const downloadReportBtn = document.getElementById("download-report-btn");

    const analyzeAgainBtn = document.getElementById("analyze-again-btn");

    const tryAnotherBtn = document.querySelector(".try-another-btn");


    /*==================================================
        INITIALIZE APPLICATION
    ==================================================*/

    initializeApplication();


    function initializeApplication() {

        initializeNavbar();

        initializeNavigation();

        initializeUploadArea();

        initializeButtons();

        console.log("====================================");

        console.log("Detectify AI Initialized");

        console.log("Backend:", BACKEND_BASE_URL);

        console.log("====================================");

    }


    /*==================================================
        NAVBAR
    ==================================================*/

    function initializeNavbar() {

        updateNavbar();

        window.addEventListener("scroll", updateNavbar);

    }


    function updateNavbar() {

        if (!navbar) return;

        if (window.scrollY > 20) {

            navbar.classList.add("scrolled");

        } else {

            navbar.classList.remove("scrolled");

        }

    }


    /*==================================================
        NAVIGATION
    ==================================================*/

    function initializeNavigation() {

        if (mobileMenuBtn) {

            mobileMenuBtn.addEventListener("click", () => {

                navLinksContainer.classList.toggle("active");

            });

        }

        document.querySelectorAll('a[href^="#"]').forEach(link => {

            link.addEventListener("click", function (e) {

                e.preventDefault();

                const target = document.querySelector(
                    this.getAttribute("href")
                );

                if (!target) return;

                target.scrollIntoView({

                    behavior: "smooth",

                    block: "start"

                });

                navLinksContainer?.classList.remove("active");

            });

        });

    }


    /*==================================================
        BUTTONS
    ==================================================*/

    function initializeButtons() {

        if (selectFileBtn) {

            selectFileBtn.addEventListener("click", () => {

                fileInput.click();

            });

        }

        if (removeFileBtn) {

            removeFileBtn.addEventListener(
                "click",
                resetApplication
            );

        }

        if (tryAnotherBtn) {

            tryAnotherBtn.addEventListener(
                "click",
                resetApplication
            );

        }

        if (analyzeAgainBtn) {

            analyzeAgainBtn.addEventListener(
                "click",
                resetApplication
            );

        }

        if (detectBtn) {

            detectBtn.addEventListener(
                "click",
                startDetection
            );

        }

        if (downloadReportBtn) {

            downloadReportBtn.addEventListener(
                "click",
                downloadReport
            );

        }

    }
    /*==================================================
        UPLOAD AREA INITIALIZATION
    ==================================================*/

    function initializeUploadArea() {

        if (!uploadArea || !fileInput) return;

        fileInput.addEventListener(
            "change",
            handleFileSelection
        );

        uploadArea.addEventListener(
            "dragover",
            handleDragOver
        );

        uploadArea.addEventListener(
            "dragleave",
            handleDragLeave
        );

        uploadArea.addEventListener(
            "drop",
            handleFileDrop
        );

    }


    /*==================================================
        DRAG EVENTS
    ==================================================*/

    function handleDragOver(event) {

        event.preventDefault();

        uploadArea.classList.add("dragging");

    }


    function handleDragLeave() {

        uploadArea.classList.remove("dragging");

    }


    function handleFileDrop(event) {

        event.preventDefault();

        uploadArea.classList.remove("dragging");

        if (!event.dataTransfer.files.length) return;

        fileInput.files = event.dataTransfer.files;

        handleFileSelection();

    }


    /*==================================================
        FILE SELECTION
    ==================================================*/

    function handleFileSelection() {

        if (!fileInput.files.length) return;

        const file = fileInput.files[0];

        const validation = validateFile(file);

        if (!validation.valid) {

            showNotification(
                validation.message,
                "error"
            );

            fileInput.value = "";

            return;

        }

        selectedFile = file;

        displaySelectedFile(file);

    }


    /*==================================================
        FILE VALIDATION
    ==================================================*/

    function validateFile(file) {

        if (!SUPPORTED_TYPES.includes(file.type)) {

            return {

                valid: false,

                message:
                    "Only JPG, JPEG, PNG, MP3 and WAV files are supported."

            };

        }

        if (file.size > MAX_FILE_SIZE) {

            return {

                valid: false,

                message:
                    "Maximum file size is 20 MB."

            };

        }

        return {

            valid: true

        };

    }


    /*==================================================
        DISPLAY SELECTED FILE
    ==================================================*/

    function displaySelectedFile(file) {

        fileName.textContent = file.name;

        fileMeta.textContent =
            `${formatFileSize(file.size)} • ${file.type}`;

        uploadArea.classList.add("hidden");

        fileInfo.classList.remove("hidden");

        analysisResults.classList.add("hidden");

        if (resultActions) {

            resultActions.classList.add("hidden");

        }

        createPreview(file);

    }


    /*==================================================
        FILE PREVIEW
    ==================================================*/

    function createPreview(file) {

        const existingPreview =
            document.querySelector(".preview-container");

        if (existingPreview) {

            existingPreview.remove();

        }

        const previewContainer =
            document.createElement("div");

        previewContainer.className =
            "preview-container";

        if (IMAGE_TYPES.includes(file.type)) {

            const image =
                document.createElement("img");

            image.className = "preview-image";

            image.src =
                URL.createObjectURL(file);

            image.onload = () => {

                URL.revokeObjectURL(image.src);

            };

            previewContainer.appendChild(image);

        }

        else if (AUDIO_TYPES.includes(file.type)) {

            const audio =
                document.createElement("audio");

            audio.className = "preview-audio";

            audio.controls = true;

            audio.src =
                URL.createObjectURL(file);

            audio.onloadeddata = () => {

                URL.revokeObjectURL(audio.src);

            };

            previewContainer.appendChild(audio);

        }

        fileInfo.appendChild(previewContainer);

    }


    /*==================================================
        RESET APPLICATION
    ==================================================*/

    function resetApplication() {

        selectedFile = null;

        lastAnalysisResult = null;

        isAnalyzing = false;

        fileInput.value = "";

        uploadArea.classList.remove("hidden");

        fileInfo.classList.add("hidden");

        analysisResults.classList.add("hidden");

        resultsContainer.innerHTML = "";

        if (resultActions) {

            resultActions.classList.add("hidden");

        }

        const preview =
            document.querySelector(".preview-container");

        if (preview) {

            preview.remove();

        }

        if (detectBtn) {

            detectBtn.disabled = false;

            detectBtn.classList.remove("btn-loading");

            detectBtn.textContent = "Detect Now";

        }

    }
    /*==================================================
        START AI DETECTION
    ==================================================*/

    async function startDetection() {

        if (isAnalyzing) return;

        if (!selectedFile) {

            showNotification(
                "Please select a file first.",
                "error"
            );

            return;

        }

        isAnalyzing = true;

        detectBtn.disabled = true;

        detectBtn.classList.add("btn-loading");

        detectBtn.textContent = "Analyzing...";

        showLoadingScreen();

        try {

            const endpoint = determineEndpoint(selectedFile);

            const formData = new FormData();

            formData.append(
                "file",
                selectedFile
            );

            console.log("Uploading to:", endpoint);

            const response = await fetch(endpoint, {

                method: "POST",

                body: formData

            });

            const data = await response.json();

            if (!response.ok) {

                throw new Error(

                    data.detail ||

                    data.error ||

                    "Analysis failed."

                );

            }

            console.log("Backend Response:", data);

            if (!data.success) {

                throw new Error(

                    data.error ||

                    "Detection failed."

                );

            }

            lastAnalysisResult = data;

            renderResults(data);

        }

        catch (error) {

            console.error(error);

            analysisResults.classList.add("hidden");

            showNotification(

                error.message ||

                "Unable to communicate with the backend.",

                "error"

            );

        }

        finally {

            isAnalyzing = false;

            detectBtn.disabled = false;

            detectBtn.classList.remove("btn-loading");

            detectBtn.textContent = "Detect Now";

        }

    }


    /*==================================================
        DETERMINE BACKEND ENDPOINT
    ==================================================*/

    function determineEndpoint(file) {

        if (IMAGE_TYPES.includes(file.type)) {

            return `${BACKEND_BASE_URL}/predict/image`;

        }

        if (AUDIO_TYPES.includes(file.type)) {

            return `${BACKEND_BASE_URL}/predict/audio`;

        }

        throw new Error(

            "Unsupported file type."

        );

    }


    /*==================================================
        LOADING SCREEN
    ==================================================*/

    function showLoadingScreen() {

        fileInfo.classList.add("hidden");

        analysisResults.classList.remove("hidden");

        if (resultActions) {

            resultActions.classList.add("hidden");

        }

        resultsContainer.innerHTML = `

            <div class="loading-analysis fade-up">

                <div class="spinner"></div>

                <h3>

                    AI Analysis In Progress

                </h3>

                <p>

                    Detectify AI is validating your file,
                    extracting features,
                    selecting the correct deep learning model,
                    and generating a prediction.

                </p>

                <div class="pipeline-loader">

                    <div class="pipeline-step"></div>
                    <div class="pipeline-step"></div>
                    <div class="pipeline-step"></div>
                    <div class="pipeline-step"></div>
                    <div class="pipeline-step"></div>

                </div>

            </div>

        `;

    }
    /*==================================================
        RENDER ANALYSIS RESULTS
    ==================================================*/

    function renderResults(data) {

        analysisResults.classList.remove("hidden");

        const result = data.result || {};

        const prediction = String(

            result.prediction || "Unknown"

        ).toLowerCase();

        const isFake = prediction === "fake";

        const confidence = Math.min(

            100,

            Math.max(

                0,

                parseFloat(

                    String(

                        result.confidence || "0%"

                    ).replace("%", "")

                ) || 0

            )

        );

        const badgeClass = isFake

            ? "fake"

            : "real";

        const badgeText = isFake

            ? "Deepfake Detected"

            : "Authentic Media";

        const mediaType =

            result.media_type ||

            (IMAGE_TYPES.includes(selectedFile.type)

                ? "Image"

                : "Audio");

        const model =

            result.model ||

            "Unknown";

        const processingTime =

            result.processing_time ||

            "--";

        const riskLevel =

            result.risk_level ||

            "--";

        const filename =

            data.filename ||

            selectedFile.name;


        const observations = isFake

            ?

            (

                mediaType === "Image"

                ?

                [

                    "Facial inconsistencies detected.",

                    "Synthetic image artefacts identified.",

                    "Visual patterns resemble AI generated content."

                ]

                :

                [

                    "Speech synthesis characteristics detected.",

                    "Voice cloning artefacts identified.",

                    "Acoustic patterns resemble generated audio."

                ]

            )

            :

            [

                "No significant manipulation detected.",

                "Media characteristics appear authentic.",

                "Prediction confidence indicates genuine media."

            ];


        resultsContainer.innerHTML = `

            <div class="report-card fade-up">

                <div class="report-header">

                    <div>

                        <div class="prediction-badge ${badgeClass}">

                            ${badgeText}

                        </div>

                        <div class="report-title">

                            AI Detection Report

                        </div>

                    </div>

                    <div class="report-date">

                        ${new Date().toLocaleString()}

                    </div>

                </div>


                <div class="metrics-grid">

                    <div class="metric-card">

                        <div class="metric-title">

                            Prediction

                        </div>

                        <div class="metric-value">

                            ${prediction.toUpperCase()}

                        </div>

                    </div>

                    <div class="metric-card">

                        <div class="metric-title">

                            Confidence

                        </div>

                        <div class="metric-value">

                            ${confidence.toFixed(2)}%

                        </div>

                    </div>

                    <div class="metric-card">

                        <div class="metric-title">

                            Media Type

                        </div>

                        <div class="metric-value">

                            ${mediaType}

                        </div>

                    </div>

                    <div class="metric-card">

                        <div class="metric-title">

                            Risk Level

                        </div>

                        <div class="metric-value">

                            ${riskLevel}

                        </div>

                    </div>

                </div>


                <div class="confidence-wrapper">

                    <div class="score-label">

                        <span>

                            Confidence Score

                        </span>

                        <span>

                            ${confidence.toFixed(2)}%

                        </span>

                    </div>

                    <div class="progress-track">

                        <div

                            class="progress-fill ${badgeClass}"

                            style="width:${confidence}%">

                        </div>

                    </div>

                </div>


                <div class="analysis-card">

                    <h4>

                        Analysis Summary

                    </h4>

                    <p>

                        Detectify AI analysed the uploaded

                        ${mediaType.toLowerCase()}

                        using

                        <strong>${model}</strong>

                        and generated the prediction shown above.

                        The confidence score represents the model's

                        certainty for this classification.

                    </p>

                </div>


                <div class="analysis-card">

                    <h4>

                        AI Observations

                    </h4>

                    <ul class="observation-list">

                        ${observations.map(item => `<li>${item}</li>`).join("")}

                    </ul>

                </div>


                <div class="analysis-card">

                    <h4>

                        File Information

                    </h4>

                    <table class="report-table">

                        <tr>

                            <td>Filename</td>

                            <td>${filename}</td>

                        </tr>

                        <tr>

                            <td>File Size</td>

                            <td>${formatFileSize(selectedFile.size)}</td>

                        </tr>

                        <tr>

                            <td>Content Type</td>

                            <td>${selectedFile.type}</td>

                        </tr>

                        <tr>

                            <td>Model Used</td>

                            <td>${model}</td>

                        </tr>

                        <tr>

                            <td>Risk Level</td>

                            <td>${riskLevel}</td>

                        </tr>

                        <tr>

                            <td>Processing Time</td>

                            <td>${processingTime}</td>

                        </tr>

                    </table>

                </div>

            </div>

        `;

        if (resultActions) {

            resultActions.classList.remove("hidden");

        }

        showNotification(

            "Analysis completed successfully.",

            "success"

        );

    }
    /*==================================================
        DOWNLOAD REPORT
    ==================================================*/

    function downloadReport() {

        if (!lastAnalysisResult) {

            showNotification(
                "No analysis available to export.",
                "error"
            );

            return;

        }

        const result = lastAnalysisResult.result || {};

        const confidence = parseFloat(

            String(result.confidence || "0%")

            .replace("%", "")

        ).toFixed(2);

        const report = `

======================================================
            DETECTIFY AI ANALYSIS REPORT
======================================================

Date:
${new Date().toLocaleString()}

Prediction:
${result.prediction || "Unknown"}

Confidence:
${confidence}%

Media Type:
${result.media_type || "Unknown"}

Model Used:
${result.model || "Unknown"}

Risk Level:
${result.risk_level || "Unknown"}

Processing Time:
${result.processing_time || "Unknown"}

Filename:
${lastAnalysisResult.filename || selectedFile.name}

Content Type:
${selectedFile.type}

File Size:
${formatFileSize(selectedFile.size)}

======================================================

Generated by Detectify AI

Master's Research Project

Researcher:
Malik Alfred Lasisi

Centre for Cyberspace Studies

Nasarawa State University, Keffi

======================================================

`;

        const blob = new Blob(

            [report],

            {

                type: "text/plain"

            }

        );

        const url = URL.createObjectURL(blob);

        const downloadLink = document.createElement("a");

        downloadLink.href = url;

        const timestamp = new Date()

            .toISOString()

            .replace(/[:.]/g, "-");

        downloadLink.download =

            `Detectify_Report_${timestamp}.txt`;

        document.body.appendChild(downloadLink);

        downloadLink.click();

        downloadLink.remove();

        URL.revokeObjectURL(url);

        showNotification(

            "Report downloaded successfully.",

            "success"

        );

    }


    /*==================================================
        FORMAT FILE SIZE
    ==================================================*/

    function formatFileSize(bytes) {

        if (bytes < 1024) {

            return `${bytes} Bytes`;

        }

        if (bytes < 1024 * 1024) {

            return `${(bytes / 1024).toFixed(2)} KB`;

        }

        return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;

    }


    /*==================================================
        NOTIFICATION SYSTEM
    ==================================================*/

    function showNotification(

        message,

        type = "info"

    ) {

        let container = document.querySelector(

            ".notification-container"

        );

        if (!container) {

            container = document.createElement("div");

            container.className =

                "notification-container";

            document.body.appendChild(container);

        }

        const notification = document.createElement("div");

        notification.className =

            `notification ${type}`;

        notification.innerHTML = `

            <span>${message}</span>

            <button>&times;</button>

        `;

        container.appendChild(notification);

        notification.querySelector("button")

            .addEventListener(

                "click",

                () => removeNotification(notification)

            );

        setTimeout(

            () => removeNotification(notification),

            5000

        );

    }


    function removeNotification(notification) {

        if (!notification) return;

        notification.style.opacity = "0";

        notification.style.transform =

            "translateX(40px)";

        setTimeout(

            () => notification.remove(),

            300

        );

    }
    /*==================================================
        GLOBAL ERROR HANDLING
    ==================================================*/

    window.addEventListener("error", event => {

        console.error("JavaScript Error:");

        console.error(event.error);

    });


    window.addEventListener(

        "unhandledrejection",

        event => {

            console.error(

                "Unhandled Promise Rejection:"

            );

            console.error(event.reason);

        }

    );


    /*==================================================
        DEVELOPMENT LOGGING
    ==================================================*/

    console.log("==========================================");

    console.log("Detectify AI Frontend Loaded");

    console.log("Backend:", BACKEND_BASE_URL);

    console.log("Image Endpoint:");

    console.log(`${BACKEND_BASE_URL}/predict/image`);

    console.log("Audio Endpoint:");

    console.log(`${BACKEND_BASE_URL}/predict/audio`);

    console.log("==========================================");


});