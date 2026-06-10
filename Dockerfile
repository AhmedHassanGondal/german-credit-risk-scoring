FROM python:3.12-slim

WORKDIR /app

# Install dependencies first to leverage Docker layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the project and install the package.
COPY . .
RUN pip install --no-cache-dir -e .

# Train the model at build time so the image ships a ready-to-serve artifact.
RUN python -m credit_risk.train --model gradient_boosting

EXPOSE 8000
CMD ["uvicorn", "credit_risk.api:app", "--host", "0.0.0.0", "--port", "8000"]
