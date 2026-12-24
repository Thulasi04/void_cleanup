FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
WORKDIR /app
RUN pip install --no-cache-dir diffusers==0.36.0 'transformers>=4.51,<5' 'accelerate>=1.6,<2' sentencepiece ftfy 'fastapi>=0.115' 'pydantic>=2' uvicorn
COPY server.py wan_inference.py ./
EXPOSE 80
CMD ["uvicorn","server:app","--host","0.0.0.0","--port","80"]
