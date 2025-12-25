import os
import wandb
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def download_model():
    api_key=os.getenv("WANDB_API_KEY")


    wandb.login(key=api_key)
    api= wandb.Api()

    model_dir= Path("model")
    model_dir.mkdir(exist_ok=True)

    try:
        model_name=os.getenv("MODEL_NAME")
        version=os.getenv("version")


        model_uri= f"{model_name}:{version}"
        print(f"Downloading model from {model_uri}")

        model_artifact= api.artifact(model_uri)
        model= model_artifact.download(root="model/")
        print(f"Model downloaded to {model}")

    except Exception as e:    
        print(f"Error downloading model: {e}")

if __name__ == "__main__":
    download_model()