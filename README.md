# Face Liveness Service

This project provides a face liveness detection service using Docker. The service is designed to be easily deployable and scalable.

## Project Structure

- `docker-compose.yml`: Defines the services, networks, and volumes for the Docker application.
- `README.md`: Documentation for the project.

## Getting Started

To get started with the face liveness service, follow these steps:

1. **Clone the repository**:
   ```
   git clone <repository-url>
   cd face-liveness-service
   ```

2. **Build and run the service**:
   Use Docker Compose to build and run the service:
   ```
   docker-compose up
   ```

3. **Access the service**:
   The service will be available at `http://localhost:8000`.

## Configuration

The service uses the image `biometrics.credissuer.com/biochq/face-liveness-service:0.0.1-SNAPSHOT`. Ensure that you have access to this image in your Docker environment.
