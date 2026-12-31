const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export class ApiError extends Error {
  constructor(message, status = 500, details = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.details = details;
  }
}

async function parseResponse(response) {
  let data = null;
  try {
    data = await response.json();
  } catch {
    // Non-JSON error response; handled below.
  }
  if (!response.ok) {
    const message =
      data?.detail ||
      data?.message ||
      `Request failed with status ${response.status}.`;
    throw new ApiError(message, response.status, data);
  }
  return data;
}

export async function extractPdf(file) {
  const formData = new FormData();
  formData.append("file", file);

  let response;
  try {
    response = await fetch(`${API_URL}/api/pdf/extract`, {
      method: "POST",
      body: formData,
    });
  } catch (error) {
    throw new ApiError(
      "Unable to connect to the backend. Make sure the FastAPI server is running.",
      0,
      error
    );
  }
  return parseResponse(response);
}

export async function translatePdf(file, direction) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("direction", direction);

  let response;
  try {
    response = await fetch(`${API_URL}/api/pdf/translate`, {
      method: "POST",
      body: formData,
    });
  } catch (error) {
    throw new ApiError(
      "Unable to connect to the backend. Make sure the FastAPI server is running.",
      0,
      error
    );
  }
  return parseResponse(response);
}

export async function analyzePdf(file, direction = "", enableOcr = true) {
  const formData = new FormData();
  formData.append("file", file);
  if (direction) formData.append("direction", direction);
  formData.append("enable_ocr", enableOcr ? "true" : "false");

  let response;
  try {
    response = await fetch(`${API_URL}/api/pdf/analyze`, {
      method: "POST",
      body: formData,
    });
  } catch (error) {
    throw new ApiError(
      "Unable to connect to the backend. Make sure the FastAPI server is running.",
      0,
      error
    );
  }
  return parseResponse(response);
}

export async function createTranslationJob(file, direction) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("direction", direction);

  let response;
  try {
    response = await fetch(`${API_URL}/api/pdf/jobs`, {
      method: "POST",
      body: formData,
    });
  } catch (error) {
    throw new ApiError(
      "Unable to connect to the backend. Make sure the FastAPI server is running.",
      0,
      error
    );
  }
  return parseResponse(response);
}

export async function getTranslationJob(jobId, includeText = true, signal) {
  let response;
  try {
    response = await fetch(
      `${API_URL}/api/pdf/jobs/${jobId}?include_text=${includeText ? "true" : "false"}`,
      { method: "GET", cache: "no-store", signal }
    );
  } catch (error) {
    if (error?.name === "AbortError") throw error;
    throw new ApiError(
      "Unable to connect to the backend. Make sure the FastAPI server is running.",
      0,
      error
    );
  }
  return parseResponse(response);
}

export async function getJobLayout(jobId) {
  let response;
  try {
    response = await fetch(`${API_URL}/api/pdf/jobs/${jobId}/layout`, {
      method: "GET",
      cache: "no-store",
    });
  } catch (error) {
    throw new ApiError(
      "Unable to connect to the backend. Make sure the FastAPI server is running.",
      0,
      error
    );
  }
  return parseResponse(response);
}

export async function markTranslationReviewed(jobId) {
  let response;
  try {
    response = await fetch(`${API_URL}/api/pdf/jobs/${jobId}/review`, {
      method: "POST",
      cache: "no-store",
      credentials: "include",
    });
  } catch (error) {
    throw new ApiError(
      "Unable to connect to the backend to record translation review.",
      0,
      error
    );
  }
  return parseResponse(response);
}

export async function acceptTranslationReviewItem(jobId, elementId) {
  let response;
  try {
    response = await fetch(
      `${API_URL}/api/pdf/jobs/${jobId}/review/items/${encodeURIComponent(elementId)}/accept`,
      {
        method: "POST",
        cache: "no-store",
        credentials: "include",
      }
    );
  } catch (error) {
    throw new ApiError(
      "Unable to connect to the backend to save this review.",
      0,
      error
    );
  }
  return parseResponse(response);
}

export async function correctTranslationReviewItem(
  jobId,
  elementId,
  translatedText
) {
  let response;
  try {
    response = await fetch(
      `${API_URL}/api/pdf/jobs/${jobId}/review/items/${encodeURIComponent(elementId)}`,
      {
        method: "PUT",
        cache: "no-store",
        credentials: "include",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ translated_text: translatedText }),
      }
    );
  } catch (error) {
    throw new ApiError(
      "Unable to connect to the backend to save this correction.",
      0,
      error
    );
  }
  return parseResponse(response);
}

export function jobPreviewUrl(jobId, page = 1, source = "auto") {
  return `${API_URL}/api/pdf/jobs/${jobId}/preview?page=${page}&source=${source}`;
}

export function jobDownloadUrl(jobId) {
  return `${API_URL}/api/pdf/jobs/${jobId}/download`;
}

function filenameFromDisposition(disposition) {
  if (!disposition) return "";
  const utf8 = disposition.match(/filename\*=UTF-8''([^;]+)/i);
  if (utf8?.[1]) {
    try {
      return decodeURIComponent(utf8[1].replace(/^"|"$/g, ""));
    } catch {
      return utf8[1];
    }
  }
  const plain = disposition.match(/filename="?([^";]+)"?/i);
  return plain?.[1]?.trim() || "";
}

async function errorFromResponse(response, fallback) {
  let data = null;
  try {
    data = await response.json();
  } catch {
    // A proxy or server failure may return HTML/plain text instead of JSON.
  }
  const message = data?.detail || data?.message || fallback;
  return new ApiError(message, response.status, data);
}

export async function downloadTranslatedPdf(jobId) {
  let response;
  try {
    response = await fetch(jobDownloadUrl(jobId), {
      method: "GET",
      cache: "no-store",
      credentials: "include",
    });
  } catch (error) {
    throw new ApiError(
      "Unable to connect to the backend to download the translated PDF.",
      0,
      error
    );
  }

  if (!response.ok) {
    throw await errorFromResponse(
      response,
      `Download failed with status ${response.status}.`
    );
  }

  const contentType = response.headers.get("content-type") || "";
  const blob = await response.blob();
  if (!blob.size) {
    throw new ApiError("The backend returned an empty translated PDF.", 502);
  }
  if (
    contentType &&
    !contentType.includes("pdf") &&
    !contentType.includes("octet-stream")
  ) {
    throw new ApiError(
      `The download returned ${contentType} instead of a PDF.`,
      502
    );
  }

  return {
    blob,
    filename: filenameFromDisposition(response.headers.get("content-disposition")),
  };
}

export function jobLayoutUrl(jobId) {
  return `${API_URL}/api/pdf/jobs/${jobId}/layout`;
}


export async function getTranslationStatus() {
  let response;
  try {
    response = await fetch(`${API_URL}/api/translation/status`, {
      method: "GET",
      cache: "no-store",
    });
  } catch (error) {
    throw new ApiError(
      "Unable to connect to the backend. Make sure the FastAPI server is running.",
      0,
      error
    );
  }
  return parseResponse(response);
}

export function getApiUrl() {
  return API_URL;
}
