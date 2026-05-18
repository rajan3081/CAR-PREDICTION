# Use an official lightweight Python runtime as a parent image
FROM python:3.11-slim

# Set environment variables for production stability
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Set the working directory in the container
WORKDIR /app

# Install system utilities and dependencies, then clean up apt cache to keep image small
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy only the requirements first to maximize Docker build caching
COPY requirements.txt .

# Install Python packages without cache to reduce image size
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the remaining project files
COPY . .

# Expose Streamlit default port 8501
EXPOSE 8501

# Run Streamlit using production flags
CMD ["streamlit", "run", "application.py", "--server.port=8501", "--server.address=0.0.0.0"]
