"""Ошибки агента с понятными сообщениями на русском языке."""


class AgentError(Exception):
    """Базовая ошибка агента. Текст сообщения показывается пользователю как есть."""


class MissingApiKeyError(AgentError):
    def __init__(self) -> None:
        super().__init__(
            "Не найден ключ Gemini API.\n"
            "1) Получите ключ на https://aistudio.google.com/apikey\n"
            "2) Скопируйте .env.example в .env в корне проекта\n"
            "3) Впишите ключ в строку GEMINI_API_KEY=..."
        )


class InputFileNotFoundError(AgentError):
    def __init__(self, path: str) -> None:
        super().__init__(f"Файл с требованиями не найден: {path}\nПроверьте путь в параметре --input.")


class UnsupportedFormatError(AgentError):
    def __init__(self, suffix: str) -> None:
        super().__init__(
            f"Формат «{suffix or 'без расширения'}» не поддерживается. "
            "Поддерживаются: .pdf, .md, .txt, .docx."
        )


class PdfNoTextLayerError(AgentError):
    def __init__(self, path: str) -> None:
        super().__init__(
            f"В PDF нет текстового слоя: {path}\n"
            "Похоже, это скан или картинка. Агент не распознаёт изображения (OCR). "
            "Сохраните документ в PDF с текстом (например, «Экспорт в PDF» из Word) "
            "или передайте .docx / .md."
        )


class EmptyDocumentError(AgentError):
    def __init__(self, path: str) -> None:
        super().__init__(f"Документ пустой или из него не удалось извлечь текст: {path}")


class DocumentReadError(AgentError):
    def __init__(self, path: str, cause: Exception) -> None:
        super().__init__(
            f"Не удалось прочитать документ: {path}\n"
            f"Причина: {type(cause).__name__}: {cause}\n"
            "Файл повреждён, защищён паролем или не соответствует расширению "
            "(например, .doc, переименованный в .docx). Пересохраните его в нужном формате."
        )


class LLMError(AgentError):
    """Модель не ответила или ответила неправильно после всех повторов."""
