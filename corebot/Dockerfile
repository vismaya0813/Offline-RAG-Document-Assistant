FROM python:3.10-slim

WORKDIR /app
COPY . .

#Upgrade pip before installing dependencies
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

#clean up cache to keep image small
RUN rm -rf /root/.cache /tmp/*

#Uvicorn command to run the app
CMD ["uvicorn", "main:app", "--reload", "--host", "0.0.0.0", "--port", "8000"]
