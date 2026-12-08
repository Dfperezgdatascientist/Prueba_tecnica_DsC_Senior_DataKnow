FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python main.py pipeline && useradd -m app && chown -R app /app
USER app
EXPOSE 8000
CMD ["python", "main.py", "serve", "--host", "0.0.0.0"]
