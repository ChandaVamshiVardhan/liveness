pipeline {
    agent any  
 
    environment {
        HARBOR_REGISTRY_URL = 'biometrics.credissuer.com'
        HARBOR_PROJECT_NAME = 'biochq'
        IMAGE_NAME = 'ooru-face-liveness-service'
        IMAGE_TAG = '1.0.0-sprint1'
        HARBOR_USERNAME = 'arpithajk'
        HARBOR_PASSWORD = 'Arpitha@123'  // Direct password (Not secure)
    }

    stages {
        stage('Checkout Code') {
            steps {
                checkout scm
            }
        }

        stage('Set Up Docker') {
            steps {
                sh 'docker version'
            }
        }

        stage('Login to Harbor') {
            steps {
                sh """
                    echo $HARBOR_PASSWORD | docker login $HARBOR_REGISTRY_URL -u $HARBOR_USERNAME --password-stdin
                """
            }
        }

        stage('Build and Push Docker Image') {
            steps {
                sh """
                    docker build -t $HARBOR_REGISTRY_URL/$HARBOR_PROJECT_NAME/$IMAGE_NAME:$IMAGE_TAG .
                    docker push $HARBOR_REGISTRY_URL/$HARBOR_PROJECT_NAME/$IMAGE_NAME:$IMAGE_TAG
                """
            }
        }
    }

    post {
        always {
            echo 'Pipeline finished.'
        }
        cleanup {
            sh "docker logout $HARBOR_REGISTRY_URL"
        }
    }
}
