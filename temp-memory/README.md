# Glints API Deployment

This repository contains the deployment configuration for the Glints API service.

## Prerequisites

- Docker
- Docker Compose
- Git (optional)

## Deployment Steps

1. Copy the following files to your VM:
   - `api.py`
   - `glints_movement_hnpb.py`
   - `requirements.txt`
   - `Dockerfile`
   - `docker-compose.yml`

2. Create a directory for the application:
   ```bash
   mkdir glints-api
   cd glints-api
   ```

3. Place all the files in the directory.

4. Build and start the service:
   ```bash
   docker-compose up -d
   ```

5. Check the service status:
   ```bash
   docker-compose ps
   ```

6. View logs:
   ```bash
   docker-compose logs -f
   ```

## Accessing the API

- API Documentation: http://localhost:8001/docs
- WebSocket Endpoint: ws://localhost:8001/ws/process/{session_id}

## Environment Configuration

The service is configured with the following environment variables:
- `NODE_ENV=production`
- `SERVICE_BASE_URL=http://biosdk.credissuer.com:5800`
- `ALLOWED_ORIGINS=http://localhost,http://biosdk.credissuer.com`

## Directory Structure

```
glints-api/
├── api.py
├── glints_movement_hnpb.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── realtime_sessions/
```

## Maintenance

- To stop the service:
  ```bash
  docker-compose down
  ```

- To rebuild and restart:
  ```bash
  docker-compose up -d --build
  ```

- To clean up old sessions:
  ```bash
  rm -rf realtime_sessions/*
  ``` 