# TruthX API

## Overview

This repository contains a Flask-based news verification API. It supports generating and validating user API keys, and it also integrates with external news provider services using environment variables.

## API Key Usage

### 1. Generate a TruthX API key

Start the app and call the `/generate_key` endpoint to get a user API key.

Example request:

```bash
curl -X POST http://localhost:5000/generate_key \
  -H "Content-Type: application/json" \
  -d '{"user_id": "your_user_id"}'
```

Example response:

```json
{
  "status": "success",
  "api_key": "<your-generated-api-key>",
  "message": "Store this key safely. You'll need it for the /verify endpoint."
}
```

### 2. Use the API key for verification

When calling `/verify`, send the generated token in the `X-API-KEY` header.

Example request:

```bash
curl -X POST http://localhost:5000/verify \
  -H "Content-Type: application/json" \
  -H "X-API-KEY: <your-generated-api-key>" \
  -d '{"text": "Sample news text to verify", "title": "Optional news title"}'
```

If the API key is missing or invalid, the response will be:

```json
{
  "error": "Invalid or missing API key. Use /generate_key to get one."
}
```

## API key storage

Valid user keys are stored in the local file:

- `api_keys.json`

This file is read on startup and updated when a new key is generated.

## External API keys

The app also uses external news service keys via environment variables. Set these in a `.env` file or in your shell environment.

Required environment variables:

- `NEWSDATA_API_KEY`
- `NEWSAPI_API_KEY`
- `GNEWS_API_KEY`
- `MEDIASTACK_API_KEY`

Example `.env` file:

```env
NEWSDATA_API_KEY=your_newsdata_key
NEWSAPI_API_KEY=your_newsapi_key
GNEWS_API_KEY=your_gnews_key
MEDIASTACK_API_KEY=your_mediastack_key
```

## Running the app

Install dependencies and run the Flask app from the repository root:

```bash
pip install -r requirements.txt
python nlp.py
```

Then use the endpoints at `http://localhost:5000`.

## Endpoints

- `POST /generate_key` - create a new TruthX API key
- `POST /verify` - verify news using `X-API-KEY`
- `GET /` - basic app info and endpoints list
