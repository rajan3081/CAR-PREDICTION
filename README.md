# 🚗 Car Price Predictor - DevOps & Production Setup (Streamlit)

This project features a fully production-ready Machine Learning web service powered by a Linear Regression model, bundled in an interactive **Streamlit** dashboard application, and equipped with a professional DevOps CI/CD pipeline using **Docker** and **Jenkins**.

---

## 📂 Project Structure

```text
CAR-PREDICTION/
└── car_price_predictor/          # Main application module (Git Repository Root)
    ├── Cleaned_Car_data.csv      # Processed dataset
    ├── quikr_car.csv             # Raw original dataset
    ├── LinearRegressionModel.pkl # Trained Scikit-Learn Model
    ├── Best_Car_Price_Model.pkl  # Alternative model pkl
    ├── application.py            # Streamlit dashboard application (Main UI)
    ├── car.py                    # ML Model training & validation script
    ├── Dockerfile                # Optimized Docker build config (Streamlit port 8501)
    ├── .dockerignore             # Docker build ignores
    ├── .gitignore                # Git exclusions
    ├── requirements.txt          # Python dependencies list
    ├── Jenkinsfile               # Jenkins declarative pipeline configuration
    └── README.md                 # Project documentation (this file)
```

---

## 🚀 Running Locally (Without Docker)

### 1. Prerequisites
- Python 3.10 or 3.11 installed
- Git

### 2. Set Up Virtual Environment (Recommended)
```bash
# Clone the repository (if not already done)
git clone https://github.com/rajan3081/CAR-PREDICTION.git
cd CAR-PREDICTION/car_price_predictor

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
```bash
streamlit run application.py
```
Open [http://localhost:8501](http://localhost:8501) in your web browser.

---

## 🐳 Docker Integration

### 1. Key Highlights of our Docker Configuration
- **Base Image**: Uses `python:3.11-slim` to reduce image size and minimize security vulnerabilities.
- **Optimization**: Layer caching is utilized by copying `requirements.txt` first.
- **Port**: Serves the application on Streamlit's native port **8501**.
- **Ignored Bloat**: The `.dockerignore` file prevents raw CSV files, training scripts (`car.py`), caching folders (`__pycache__`), and IDE files from being uploaded into the final image, reducing build size dramatically.

### 2. Essential Docker Commands

| Operation | Command |
|---|---|
| **Build Image** | `docker build -t rajan3081/car-price-predictor:latest .` |
| **Run Container** | `docker run -d --name car-predictor -p 8501:8501 rajan3081/car-price-predictor:latest` |
| **View Running Container** | `docker ps` |
| **Check Container Logs** | `docker logs -f car-predictor` |
| **Stop Container** | `docker stop car-predictor` |
| **Start Stopped Container** | `docker start car-predictor` |
| **Remove Container** | `docker rm car-predictor` |
| **Remove Docker Image** | `docker rmi rajan3081/car-price-predictor:latest` |

---

## ⛓️ Jenkins CI/CD Pipeline Setup

The project includes a declarative `Jenkinsfile` that defines a full software delivery lifecycle.

### Pipeline Stages Included:
1. **Clone/Checkout**: Pulls code automatically when a push occurs.
2. **Python Validation**: Runs syntax & structural integrity checks on your Streamlit application script.
3. **Build Image**: Packages the application into a Docker image with an incremental tag based on the Jenkins build number.
4. **Test Docker Container**: Spins up a temporary staging container on port `8502` and tests its health endpoint `/_stcore/health`. If the test fails, the build fails, and the container is torn down.
5. **Docker Hub Push**: Authenticates using Jenkins credentials and pushes the image to Docker Hub under `rajan3081/car-price-predictor-streamlit` (master branch only).
6. **Local Deployment**: Replaces the old running production container with the new version seamlessly on port **8501**.

---

## 🛠️ Complete DevOps & CI/CD Installation Guide

### Step 1: Install Jenkins and Docker

#### A. Install Docker
- **Windows**: Install [Docker Desktop](https://www.docker.com/products/docker-desktop/). Ensure WSL2 integration is checked.
- **Linux (Ubuntu)**:
  ```bash
  sudo apt-get update
  sudo apt-get install -y docker.io
  sudo systemctl enable --now docker
  ```

#### B. Install Jenkins
- **Recommended (Run inside Docker)**:
  ```bash
  docker run -d \
    --name jenkins-blueocean \
    -p 8080:8080 -p 50000:50000 \
    -v jenkins-data:/var/jenkins_home \
    -v /var/run/docker.sock:/var/run/docker.sock \
    --restart unless-stopped \
    jenkins/jenkins:lts
  ```
  *(Note: Mounting `/var/run/docker.sock` allows Jenkins to communicate with the host’s Docker daemon to build images.)*

- **Linux Native**: Install Java 17 and install Jenkins via official Debian/RedHat repository. Add Jenkins user to the docker group:
  ```bash
  sudo usermod -aG docker jenkins
  sudo systemctl restart jenkins
  ```

---

### Step 2: Configure Jenkins Credentials & Plugins

1. **Install Necessary Plugins**:
   - Go to **Manage Jenkins** ➡️ **Plugins** ➡️ **Available Plugins**.
   - Search and install:
     - `Git` / `GitHub Integration`
     - `Docker Pipeline`
     - `Pipeline: Stage View`
     - `Credentials Binding`

2. **Set up Docker Hub Credentials**:
   - Go to **Manage Jenkins** ➡️ **Credentials** ➡️ **System** ➡️ **Global credentials** ➡️ **Add Credentials**.
   - **Kind**: `Username with password`
   - **Username**: `rajan3081` (Your Docker Hub Username)
   - **Password**: *[Your Docker Hub Access Token / Password]*
   - **ID**: `docker-hub-credentials` *(Must match the `DOCKER_HUB_CREDS` variable in the `Jenkinsfile`)*
   - Click **Create**.

---

### Step 3: Create Jenkins Pipeline Job

1. Open Jenkins dashboard and click **New Item**.
2. Enter name: `car-price-predictor-pipeline` and select **Pipeline**, click **OK**.
3. Under **General**, check **GitHub project** and enter `https://github.com/rajan3081/CAR-PREDICTION`.
4. Under **Build Triggers**, check **GitHub hook trigger for GITScm polling** (enables automatic builds).
5. Scroll down to **Pipeline** section:
   - **Definition**: `Pipeline script from SCM`
   - **SCM**: `Git`
   - **Repository URL**: `https://github.com/rajan3081/CAR-PREDICTION.git`
   - **Credentials**: None (if public) or add your GitHub token if private.
   - **Branch Specifier**: `*/master` (or `*/main`)
   - **Script Path**: `car_price_predictor/Jenkinsfile` *(Since the repository contains the project subfolder)*
6. Click **Save**.

---

### Step 4: Configure GitHub Webhook for Auto CI/CD

To make GitHub trigger a Jenkins build automatically every time you push code:

1. Go to your GitHub repository: `https://github.com/rajan3081/CAR-PREDICTION`.
2. Click **Settings** ➡️ **Webhooks** ➡️ **Add webhook**.
3. Enter **Payload URL**: `http://<YOUR_JENKINS_PUBLIC_IP>:8080/github-webhook/`
   - *(Note: Ensure the `/` at the end is included!)*
   - *(Tip: For local testing behind a router, use [ngrok](https://ngrok.com/) to expose port 8080: `ngrok http 8080` and use the ngrok URL).*
4. **Content type**: `application/json`
5. **Which events**: Select `Just the push event`.
6. Click **Add webhook**.

---

## 🌐 Production Deployment Suggestions

When you are ready to host the Dockerized application on the web, choose from these free/low-cost platforms:

### 1. Render (Free / Easy)
- **Deployment Type**: Web Service
- **Source**: Directly connect your GitHub repo or use a Docker image from Docker Hub.
- **Setup**:
  - Select "New Web Service".
  - Connect your GitHub repo.
  - Set **Environment** to `Docker`.
  - Render will automatically read the `Dockerfile` inside `car_price_predictor` and expose port 8501.

### 2. Railway (Free Tier / Highly Scalable)
- **Deployment Type**: Containers
- **Setup**:
  - Select "New Project" ➡️ "Deploy from GitHub repo".
  - Under settings, set root directory to `car_price_predictor`.
  - Railway automatically builds and runs the `Dockerfile` on a public subdomain.

### 3. AWS EC2 (Highly Professional)
- Spin up a free-tier Ubuntu `t2.micro` instance.
- Install Docker.
- Pull and run your Streamlit container:
  ```bash
  docker pull rajan3081/car-price-predictor-streamlit:latest
  docker stop car-predictor-streamlit-prod || true
  docker rm car-predictor-streamlit-prod || true
  docker run -d --name car-predictor-streamlit-prod -p 80:8501 rajan3081/car-price-predictor-streamlit:latest
  ```

---

## 🔐 Security & Secret Management Best Practices

1. **Environment Variables**: Never hardcode database credentials, APIs, or keys in your python files. Use the `python-dotenv` package and reference variables using `os.getenv('VAR_NAME')`.
2. **Docker Secrets**: In production environments (like AWS or Docker Swarm), use Docker Secrets or Vault to securely mount certificates and API credentials inside containers.
3. **Jenkins Credential Storage**: Never save passwords or keys directly inside the `Jenkinsfile` text. Always use the Jenkins Credentials store and reference them dynamically using `withCredentials()` as implemented in this pipeline.
4. **Minimal Docker Container Permissions**: By default, containers run as root. In high-security systems, define a non-root system user inside the `Dockerfile` to launch the app:
   ```dockerfile
   RUN useradd -m myuser
   USER myuser
   ```
