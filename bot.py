import os
import json
import logging
import asyncio
from datetime import datetime, timedelta
from collections import defaultdict
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, MessageHandler, filters, ContextTypes, CommandHandler
import aiohttp
from logging.handlers import RotatingFileHandler

# Настройка логирования
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Создаем RotatingFileHandler
handler = RotatingFileHandler('bot.log', maxBytes=5*1024*1024, backupCount=5)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

# Также добавляем консольный вывод
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

load_dotenv()

# Конфигурация
TELEGRAM_API_KEY = os.getenv("TELEGRAM_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", "Ты - полезный ИИ-ассистент. Отвечай кратко и по делу.")

# Настройки
MAX_CONTEXT_MESSAGES = 100
MAX_MESSAGE_LENGTH = 4096  # Лимит Telegram
RATE_LIMIT_MESSAGES = 10   # Максимум сообщений
RATE_LIMIT_PERIOD = 60     # За период (секунды)
REQUEST_TIMEOUT = 30       # Таймаут запроса к API
CONTEXT_FILE = "user_context.json"
FEEDBACK_FILE = "feedback.txt"

# Хранилища данных
user_context: dict[int, list] = {}
user_rate_limit: dict[int, list] = defaultdict(list)


def save_context():
    """Сохраняет контекст пользователей в файл"""
    try:
        with open(CONTEXT_FILE, "w", encoding="utf-8") as f:
            json.dump(user_context, f, ensure_ascii=False, indent=4)
    except Exception as e:
        logger.error(f"Ошибка при сохранении контекста: {e}")


def load_context():
    """Загружает контекст пользователей из файла"""
    global user_context
    try:
        with open(CONTEXT_FILE, "r", encoding="utf-8") as f:
            user_context = json.load(f)
            # Преобразуем ключи к int
            user_context = {int(k): v for k, v in user_context.items()}
    except FileNotFoundError:
        user_context = {}
    except Exception as e:
        logger.error(f"Ошибка при загрузке контекста: {e}")
        user_context = {}


def check_rate_limit(user_id: int) -> bool:
    """Проверка rate limit для пользователя"""
    now = datetime.now()
    cutoff = now - timedelta(seconds=RATE_LIMIT_PERIOD)
    
    # Очищаем старые записи
    user_rate_limit[user_id] = [
        timestamp for timestamp in user_rate_limit[user_id] 
        if timestamp > cutoff
    ]
    
    # Проверяем лимит
    if len(user_rate_limit[user_id]) >= RATE_LIMIT_MESSAGES:
        return False
    
    user_rate_limit[user_id].append(now)
    return True


def split_message(text: str, max_length: int = MAX_MESSAGE_LENGTH) -> list[str]:
    """Разбивает длинное сообщение на части"""
    if len(text) <= max_length:
        return [text]
    
    parts = []
    while text:
        if len(text) <= max_length:
            parts.append(text)
            break
        
        # Ищем место для разбивки (по переносу строки или пробелу)
        split_pos = text.rfind('\n', 0, max_length)
        if split_pos == -1:
            split_pos = text.rfind(' ', 0, max_length)
        if split_pos == -1:
            split_pos = max_length
        
        parts.append(text[:split_pos])
        text = text[split_pos:].lstrip()
    
    return parts


async def ask_groq(messages: list) -> str:
    """Асинхронный запрос к Groq API с историей сообщений и retry"""
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages

    data = {
        "model": GROQ_MODEL,
        "messages": full_messages,
        "max_tokens": 1000,
        "temperature": 0.7
    }

    max_retries = 3
    for attempt in range(max_retries):
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    url,
                    headers=headers,
                    json=data,
                    timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
                ) as response:
                    result = await response.json()

                    if response.status != 200:
                        error_msg = result.get('error', {}).get('message', 'Неизвестная ошибка')
                        logger.error(f"Groq API error (attempt {attempt+1}): {error_msg}")
                        if attempt < max_retries - 1:
                            delay = 2 ** attempt  # Exponential backoff
                            logger.info(f"Retrying in {delay} seconds...")
                            await asyncio.sleep(delay)
                            continue
                        return f"❌ Ошибка API: {error_msg}"

                    if 'choices' in result:
                        return result['choices'][0]['message']['content']
                    else:
                        return "❌ Некорректный ответ от API"

        except asyncio.TimeoutError:
            logger.warning(f"Groq API timeout (attempt {attempt+1})")
            if attempt < max_retries - 1:
                delay = 2 ** attempt
                logger.info(f"Retrying in {delay} seconds...")
                await asyncio.sleep(delay)
                continue
            return "⏱️ Превышено время ожидания ответа. Попробуй ещё раз."
        except aiohttp.ClientError as e:
            logger.error(f"Network error (attempt {attempt+1}): {e}")
            if attempt < max_retries - 1:
                delay = 2 ** attempt
                logger.info(f"Retrying in {delay} seconds...")
                await asyncio.sleep(delay)
                continue
            return f"❌ Ошибка сети: {str(e)}"
        except Exception as e:
            logger.exception(f"Unexpected error (attempt {attempt+1}): {e}")
            if attempt < max_retries - 1:
                delay = 2 ** attempt
                logger.info(f"Retrying in {delay} seconds...")
                await asyncio.sleep(delay)
                continue
            return f"❌ Неожиданная ошибка: {str(e)}"

    return "❌ Все попытки запроса к API исчерпаны."


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /start"""
    user = update.message.from_user
    logger.info(f"User {user.id} ({user.username}) started the bot")
    
    await update.message.reply_text(
        f"👋 Привет, {user.first_name}!\n\n"
        "Я чат-бот с искусственным интеллектом на базе Groq.\n\n"
        "📝 **Доступные команды:**\n"
        "/start - начать работу\n"
        "/clear - очистить историю диалога\n"
        "/status - статус бота\n"
        "/help - справка\n\n"
        "Просто напиши мне сообщение! 💬",
        parse_mode='Markdown'
    )


async def clear_context(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /clear - очищает контекст беседы"""
    user_id = update.message.from_user.id

    if user_id in user_context:
        msg_count = len(user_context[user_id])
        user_context[user_id] = []
        save_context()
        logger.info(f"User {user_id} cleared context ({msg_count} messages)")
        await update.message.reply_text(f"🧹 История очищена! Удалено {msg_count} сообщений.")
    else:
        await update.message.reply_text("📭 История уже пуста.")


async def reset_context(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /reset - очищает контекст беседы (синоним /clear)"""
    await clear_context(update, context)


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /status - показывает статус бота"""
    user_id = update.message.from_user.id
    context_size = len(user_context.get(user_id, []))
    
    # Подсчёт оставшихся сообщений по rate limit
    now = datetime.now()
    cutoff = now - timedelta(seconds=RATE_LIMIT_PERIOD)
    recent_messages = len([
        t for t in user_rate_limit[user_id] 
        if t > cutoff
    ])
    remaining = max(0, RATE_LIMIT_MESSAGES - recent_messages)
    
    await update.message.reply_text(
        "📊 **Статус бота:**\n\n"
        f"🤖 Модель: `{GROQ_MODEL}`\n"
        f"💾 Сообщений в контексте: {context_size}/{MAX_CONTEXT_MESSAGES}\n"
        f"⏱️ Лимит сообщений: {remaining}/{RATE_LIMIT_MESSAGES} (за {RATE_LIMIT_PERIOD} сек)\n"
        f"✅ Статус: работает",
        parse_mode='Markdown'
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Команда /help"""
    await update.message.reply_text(
        "ℹ️ **Справка**\n\n"
        "Просто напиши мне сообщение, и я отвечу с помощью ИИ!\n\n"
        "**Особенности:**\n"
        f"• Помню последние {MAX_CONTEXT_MESSAGES} сообщений диалога\n"
        f"• Лимит: {RATE_LIMIT_MESSAGES} сообщений за {RATE_LIMIT_PERIOD} секунд\n"
        "• Поддержка длинных ответов с автоматическим разбиением\n\n"
        "**Команды:**\n"
        "/clear - очистить историю\n"
        "/status - статус бота\n"
        "/help - эта справка",
        parse_mode='Markdown'
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Обработка текстовых сообщений"""
    user_id = update.message.from_user.id
    user_text = update.message.text.strip()

    # Игнорируем пустые сообщения
    if not user_text:
        return

    # Проверка длины сообщения
    if len(user_text) > 1000:
        await update.message.reply_text("⚠️ Сообщение слишком длинное! Максимум 1000 символов.")
        return

    # Проверка rate limit
    if not check_rate_limit(user_id):
        await update.message.reply_text(
            f"⚠️ Слишком много сообщений! Подожди немного.\n"
            f"Лимит: {RATE_LIMIT_MESSAGES} сообщений за {RATE_LIMIT_PERIOD} секунд."
        )
        return

    # Инициализация контекста пользователя
    if user_id not in user_context:
        user_context[user_id] = []

    # Добавляем сообщение пользователя
    user_context[user_id].append({"role": "user", "content": user_text})

    # Ограничиваем размер контекста
    if len(user_context[user_id]) > MAX_CONTEXT_MESSAGES:
        user_context[user_id] = user_context[user_id][-MAX_CONTEXT_MESSAGES:]

    # Сохраняем контекст
    save_context()

    # Показываем индикатор набора
    await update.message.chat.send_action("typing")

    logger.info(f"User {user_id}: {user_text[:50]}...")

    # Получаем ответ от AI
    ai_response = await ask_groq(user_context[user_id])

    # Добавляем ответ в контекст
    user_context[user_id].append({"role": "assistant", "content": ai_response})

    # Сохраняем контекст после ответа
    save_context()

    # Отправляем ответ (с разбивкой на части если нужно)
    message_parts = split_message(ai_response)
    for part in message_parts:
        await update.message.reply_text(part)
        if len(message_parts) > 1:
            await asyncio.sleep(0.5)  # Небольшая задержка между частями


async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Глобальный обработчик ошибок"""
    logger.error(f"Exception while handling an update: {context.error}")
    
    if update and update.message:
        await update.message.reply_text(
            "❌ Произошла ошибка при обработке сообщения. Попробуй ещё раз."
        )


def main():
    """Запуск бота"""
    # Проверка API ключей
    if not TELEGRAM_API_KEY:
        raise ValueError("❌ TELEGRAM_API_KEY не найден в .env файле!")
    if not GROQ_API_KEY:
        raise ValueError("❌ GROQ_API_KEY не найден в .env файле!")

    # Загружаем контекст при запуске
    load_context()

    # Создание приложения
    application = Application.builder().token(TELEGRAM_API_KEY).build()

    # Регистрация обработчиков команд
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("clear", clear_context))
    application.add_handler(CommandHandler("status", status_command))
    application.add_handler(CommandHandler("help", help_command))
    
    # Обработчик текстовых сообщений
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    # Глобальный обработчик ошибок
    application.add_error_handler(error_handler)
    
    logger.info("✅ Bot is starting...")
    logger.info(f"🤖 Model: {GROQ_MODEL}")
    logger.info(f"📊 Context limit: {MAX_CONTEXT_MESSAGES} messages")
    logger.info(f"⏱️ Rate limit: {RATE_LIMIT_MESSAGES} msgs / {RATE_LIMIT_PERIOD} sec")
    
    application.run_polling(drop_pending_updates=True)


if __name__ == '__main__':
    main()
