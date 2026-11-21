import tomllib
from pathlib import Path
from pydantic import BaseModel


# Define one BaseModel class for every [section] in the config.toml
class PathsConfig(BaseModel):
    raw_data_data_folder: Path


# Example of a second class

# class ModelConfig(BaseModel):
#     learning_rate: float = 0.05  #Can define default values if missing in the toml file
#     max_depth: int
#     features: list[str]
#     use_gpu: bool = False


# Define the main Settings class that groups all the sections defined above
class Settings(BaseModel):
    paths: PathsConfig
    # model: ModelConfig # Example for a second section

    @classmethod
    def load(
        cls, toml_path: str | Path = Path(__file__).resolve().parent / "config.toml"
    ) -> "Settings":
        """
        Read TOML file in binary mode and validate the Pydantic structure
        """
        path = Path(toml_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Didn't find the configuration file at: {path.resolve()}"
            )

        # IMPORTANT: tomllib always requires the file to be opened in binary mode ("rb")
        with open(path, "rb") as f:
            raw_data = tomllib.load(f)

        return cls.model_validate(raw_data)


# Instantiate the object only once to be able to import it from anywhere in the project
settings = Settings.load()
