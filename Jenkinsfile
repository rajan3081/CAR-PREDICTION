pipeline {
    agent any

    environment {
        // Define repository and registry info
        DOCKER_HUB_USER  = 'rajan3081'
        IMAGE_NAME       = 'car-price-predictor-streamlit'
        IMAGE_TAG        = "${env.BUILD_NUMBER}"
        CONTAINER_NAME   = 'car-predictor-streamlit-prod'
        PORT_HOST        = '8501'
        PORT_CONTAINER   = '8501'
        
        // Credentials ID configured in Jenkins Credentials Manager
        DOCKER_HUB_CREDS = 'docker-hub-credentials' 
    }

    options {
        timeout(time: 1, unit: 'HOURS')
        buildDiscarder(logRotator(numToKeepStr: '10'))
        disableConcurrentBuilds()
    }

    stages {
        stage('Clone / Checkout') {
            steps {
                echo 'Checking out source code from Git...'
                checkout scm
            }
        }

        stage('Python Checks & Validation') {
            steps {
                echo 'Validating Streamlit application script...'
                sh 'python3 -m py_compile application.py'
            }
        }

        stage('Build Docker Image') {
            steps {
                echo "Building Docker image: ${DOCKER_HUB_USER}/${IMAGE_NAME}:${IMAGE_TAG}..."
                sh "docker build -t ${DOCKER_HUB_USER}/${IMAGE_NAME}:${IMAGE_TAG} ."
                sh "docker tag ${DOCKER_HUB_USER}/${IMAGE_NAME}:${IMAGE_TAG} ${DOCKER_HUB_USER}/${IMAGE_NAME}:latest"
            }
        }

        stage('Test Docker Container') {
            steps {
                echo 'Running integration test on Streamlit container...'
                // Run in background on port 8502 for testing
                sh "docker run -d --name temp-test-container -p 8502:${PORT_CONTAINER} ${DOCKER_HUB_USER}/${IMAGE_NAME}:${IMAGE_TAG}"
                
                // Allow Streamlit web server time to spin up
                sleep 8
                
                // Test endpoint accessibility using curl
                sh "curl --fail http://localhost:8502/_stcore/health || (docker stop temp-test-container && docker rm temp-test-container && exit 1)"
                
                echo 'Streamlit service health check passed! Cleaning up test container...'
                sh "docker stop temp-test-container"
                sh "docker rm temp-test-container"
            }
        }

        stage('Docker Hub Push') {
            when {
                branch 'master' // Only push to registry on master branch commits
            }
            steps {
                echo 'Logging in to Docker Hub and pushing image...'
                withCredentials([usernamePassword(credentialsId: "${DOCKER_HUB_CREDS}", usernameVariable: 'DOCKER_USER', passwordVariable: 'DOCKER_PASS')]) {
                    sh "echo \$DOCKER_PASS | docker login -u \$DOCKER_USER --password-stdin"
                    sh "docker push ${DOCKER_HUB_USER}/${IMAGE_NAME}:${IMAGE_TAG}"
                    sh "docker push ${DOCKER_HUB_USER}/${IMAGE_NAME}:latest"
                }
                echo 'Docker image successfully pushed to registry!'
            }
        }

        stage('Production Deployment') {
            steps {
                echo 'Deploying Streamlit container locally...'
                // Stop and remove old running container if it exists
                sh """
                    docker stop ${CONTAINER_NAME} || true
                    docker rm ${CONTAINER_NAME} || true
                """
                // Launch new container
                sh "docker run -d --name ${CONTAINER_NAME} -p ${PORT_HOST}:${PORT_CONTAINER} --restart unless-stopped ${DOCKER_HUB_USER}/${IMAGE_NAME}:latest"
                echo 'Deployment successful! Streamlit application is live on port 8501.'
            }
        }
    }

    post {
        always {
            echo 'Pipeline finished. Cleaning up workspace build leftovers...'
            cleanWs()
        }
        success {
            echo 'Build, tests, and deployment succeeded!'
        }
        failure {
            echo 'Pipeline failed! Please inspect logs.'
        }
        cleanup {
            echo 'Pruning unused or dangling Docker images/containers...'
            sh 'docker image prune -f'
        }
    }
}
