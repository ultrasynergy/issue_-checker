from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Issue Duplicate Checker"
    github_token: str = ""
    github_tokens: str = ""
    github_owner: str = "PlatformNetwork"
    github_repo: str = "bounty-challenge"
    maintainer_logins: str = "echobt"
    openai_api_key: str = ""
    openai_embedding_model: str = "text-embedding-3-small"

    database_url: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/issue_checker"

    sync_interval_seconds: int = 180
    enable_background_sync: bool = True
    issue_fetch_page_size: int = 100
    sync_max_issues_per_run: int = 150
    initial_sync_max_issues: int = 300

    def maintainer_set(self) -> set[str]:
        return {x.strip().lower() for x in self.maintainer_logins.split(",") if x.strip()}

    def github_token_list(self) -> list[str]:
        tokens = [x.strip() for x in self.github_tokens.split(",") if x.strip()]
        if tokens:
            return tokens
        if self.github_token.strip():
            return [self.github_token.strip()]
        return []


settings = Settings()
