
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_ADMIN_API_KEY = "demo-secret-key-2026"


class Settings(BaseSettings):
    # OpenAI Settings
    OPENAI_API_KEY: str = Field(default="sk-proj-your-openai-api-key-here", description="OpenAI API Key")
    EMBEDDING_MODEL: str = Field(default="text-embedding-3-small", description="OpenAI embedding model")
    CHAT_MODEL: str = Field(default="gpt-4o-mini", description="OpenAI chat completion model")

    # Supabase Settings
    SUPABASE_URL: str = Field(default="https://your-project.supabase.co", description="Supabase project URL")
    SUPABASE_SERVICE_ROLE_KEY: str = Field(default="your-supabase-service-role-key-here", description="Supabase service role secret key")

    # Security & Administration
    ADMIN_API_KEY: str = Field(default=DEFAULT_ADMIN_API_KEY, description="API key to protect ingestion endpoints")
    ALLOWED_ORIGINS: str = Field(default="*", description="Allowed CORS origins, comma-separated or *")

    # Server Runtime Settings
    HOST: str = Field(default="0.0.0.0", description="Server bind host")
    PORT: int = Field(default=8000, description="Server port")
    ENVIRONMENT: str = Field(default="development", description="Runtime environment")
    LOG_LEVEL: str = Field(default="INFO", description="Log level")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @model_validator(mode="after")
    def validate_production_secrets(self) -> "Settings":
        if self.ENVIRONMENT.strip().lower() == "production" and (
            not self.ADMIN_API_KEY.strip() or self.ADMIN_API_KEY.strip() == DEFAULT_ADMIN_API_KEY
        ):
            raise ValueError(
                "ADMIN_API_KEY must be set to a strong non-default value when ENVIRONMENT=production."
            )
        return self

    @property
    def cors_origins(self) -> list[str]:
        if not self.ALLOWED_ORIGINS or self.ALLOWED_ORIGINS.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.ALLOWED_ORIGINS.split(",") if origin.strip()]

    @property
    def is_supabase_configured(self) -> bool:
        return bool(
            self.SUPABASE_URL 
            and "your-project" not in self.SUPABASE_URL 
            and self.SUPABASE_SERVICE_ROLE_KEY 
            and "your-supabase" not in self.SUPABASE_SERVICE_ROLE_KEY
        )

    @property
    def is_openai_configured(self) -> bool:
        return bool(
            self.OPENAI_API_KEY 
            and not self.OPENAI_API_KEY.startswith("sk-proj-your-openai")
            and len(self.OPENAI_API_KEY.strip()) > 10
        )


settings = Settings()

