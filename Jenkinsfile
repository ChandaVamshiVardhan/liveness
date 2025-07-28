pipeline {
    agent any

    environment {
        HARBOR_REGISTRY_URL = 'biometrics.credissuer.com'
        HARBOR_PROJECT_NAME = 'biochq'
        IMAGE_NAME = 'ooru-face-liveness-service'
        IMAGE_TAG = '0.0.1-sprint1'
        HARBOR_USERNAME = 'arpithajk'
        HARBOR_PASSWORD = 'Arpitha@123'

        STAGING_SSH_USER = 'ubuntu'
        STAGING_SSH_HOST = '13.201.42.19'
        STAGING_SSH_KEY = '/home/ubuntu/.ssh/id_rsa'  // Adjust if Jenkins runs as a different user
        STAGING_APP_DIR = '/home/ubuntu/biosdk-deployment/ooru-face-liveness-service'
    }

    stages {
        stage('Checkout Code') {
            steps {
                checkout scm
            }
        }

        stage('Build and Push Docker Image') {
            steps {
                sh '''
                    set -e
                    docker build -t $HARBOR_REGISTRY_URL/$HARBOR_PROJECT_NAME/$IMAGE_NAME:$IMAGE_TAG .
                    echo "$HARBOR_PASSWORD" | docker login $HARBOR_REGISTRY_URL -u $HARBOR_USERNAME --password-stdin
                    docker push $HARBOR_REGISTRY_URL/$HARBOR_PROJECT_NAME/$IMAGE_NAME:$IMAGE_TAG
                    docker logout $HARBOR_REGISTRY_URL
                '''
            }
        }

        stage('Deploy to Staging VM') {
            steps {
                sh """
                    ssh -i $STAGING_SSH_KEY -o StrictHostKeyChecking=no $STAGING_SSH_USER@$STAGING_SSH_HOST << 'EOF'
                      set -e
                      echo "$HARBOR_PASSWORD" | docker login $HARBOR_REGISTRY_URL -u $HARBOR_USERNAME --password-stdin
                      cd $STAGING_APP_DIR
                      docker-compose pull $HARBOR_REGISTRY_URL/$HARBOR_PROJECT_NAME/$IMAGE_NAME:$IMAGE_TAG
                      docker-compose down
                      docker-compose up -d --remove-orphans
                      docker logout $HARBOR_REGISTRY_URL
                    EOF
                """
            }
        }
    }

    post {
        always {
            echo 'Pipeline finished.'
        }
    }
}
