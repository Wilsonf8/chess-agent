from fastapi import FastAPI

from api.analyze import router as analyze_router

app = FastAPI()
app.include_router(analyze_router)


@app.get("/")
async def root():
    return {"message": "Hello from python-engine!"}
