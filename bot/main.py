"""Discord bot main entry point.

Run with::

    python -m bot.main

Reads configuration from .env:
    DISCORD_BOT_TOKEN     - bot's authentication token (required)
    DISCORD_GUILD_ID      - test server's ID (optional; logged at startup)
    SUPABASE_URL          - Supabase project URL (required)
    SUPABASE_SERVICE_KEY  - Supabase secret key for writes (required)
    OPENAI_API_KEY        - for the GPT classifier (required)

Behavior on startup:
    1. Loads .env, validates required vars
    2. Loads the production classifier (ensemble + adversarial preprocessor)
       — this takes ~10 seconds because the HF model has to load
    3. Connects to Discord, registers slash commands
    4. Logs a startup heartbeat to bot_health
    5. Listens for messages and classifies each one

On each message:
    1. Skip if the author is a bot or the text is empty/too short
    2. Run through the classifier
    3. Apply the conservative policy (decide_action)
    4. Log the decision to Supabase
    5. If the policy says to react, add the reaction emoji

Heartbeat every 5 minutes so the dashboard can show bot uptime.

Privacy:
    * Messages are truncated to 280 chars before logging (see
      SupabaseStore.MAX_LOGGED_TEXT_LEN)
    * Bot announces itself with /about command and on join
    * No DMs are read, no voice channels are touched
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Make sure src/ is importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

import discord
from discord import app_commands

from src.bot.policy import decide_action, should_skip_message
from src.classifiers.ensemble_classifier import EnsembleClassifier
from src.classifiers.gpt_classifier import GPTClassifier
from src.classifiers.hf_classifier import HFClassifier
from src.preprocessing.adversarial import AdversarialPreprocessor
from src import prompts as P
from src.storage.supabase_client import SupabaseStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("bot")
# Discord library logs are very chatty at INFO level
logging.getLogger("discord").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

BOT_VERSION = "phase4-mvp-v1"
HEARTBEAT_INTERVAL_SECONDS = 300  # 5 minutes


def build_production_classifier() -> EnsembleClassifier:
    """Construct the Phase 3 production classifier:
    HF + GPT v4 ensemble with adversarial preprocessor wired into GPT.
    """
    logger.info("Loading production classifier (ensemble + adversarial PP)…")
    preprocessor = AdversarialPreprocessor()
    gpt = GPTClassifier(
        system_prompt=P.PROMPT_V4,
        prompt_version="v4",
        preprocessor=preprocessor,
    )
    hf = HFClassifier()  # Cardiff NLP twitter-roberta-base-hate-latest
    ensemble = EnsembleClassifier(hf=hf, gpt=gpt)
    logger.info("Classifier ready: %s", ensemble.name)
    return ensemble


# ---------------------------------------------------------------------------
# Discord client
# ---------------------------------------------------------------------------

class ModerationBot(discord.Client):
    """Discord bot that classifies every message in real time."""

    def __init__(self, classifier, store: SupabaseStore):
        intents = discord.Intents.default()
        # Required to read message contents — must also be enabled in the
        # Developer Portal under "Privileged Gateway Intents".
        intents.message_content = True
        intents.members = True
        super().__init__(intents=intents)

        self.classifier = classifier
        self.store = store
        self.tree = app_commands.CommandTree(self)
        self.messages_processed = 0
        self._heartbeat_task: asyncio.Task | None = None

    async def setup_hook(self) -> None:
        """Register slash commands and start the heartbeat loop."""
        self._register_commands()

        # Sync globally — for a real prod bot we'd sync per-guild for speed
        try:
            synced = await self.tree.sync()
            logger.info("Synced %d slash commands globally", len(synced))
        except Exception as e:
            logger.warning("Failed to sync slash commands: %s", e)

        # Start the periodic heartbeat task
        self._heartbeat_task = self.loop.create_task(self._heartbeat_loop())

    def _register_commands(self) -> None:
        @self.tree.command(
            name="about",
            description="Information about this hate-speech moderation bot",
        )
        async def about(interaction: discord.Interaction) -> None:
            embed = discord.Embed(
                title="Hate Speech Moderation Bot",
                description=(
                    "This bot reads messages in this server and classifies them "
                    "using an ensemble of two AI classifiers (a local "
                    "RoBERTa model + GPT-4o-mini). Classifications are "
                    "logged so human moderators can review them.\n\n"
                    "**What this bot does:**\n"
                    "• Reads every message in channels it has access to\n"
                    "• Runs each through the classifier\n"
                    "• Logs the decision to a private database\n"
                    "• Adds a reaction emoji on flagged content "
                    "(⚠️ HIGH, 🚩 MEDIUM, 🤖 disagreement)\n\n"
                    "**What this bot does NOT do:**\n"
                    "• Read your DMs\n"
                    "• Delete messages\n"
                    "• Mute or kick anyone\n"
                    "• Read voice channels\n\n"
                    "This is a graduate research project. "
                    "All actions are recorded for moderator review."
                ),
                color=discord.Color.blue(),
            )
            embed.set_footer(
                text=f"Bot version {BOT_VERSION} • Classifier: ensemble v4"
            )
            await interaction.response.send_message(embed=embed, ephemeral=True)

    async def on_ready(self) -> None:
        logger.info("Logged in as %s (id=%s)", self.user, self.user.id if self.user else "?")
        logger.info("Connected to %d guild(s):", len(self.guilds))
        for g in self.guilds:
            logger.info("  - %s (id=%s, %d members)", g.name, g.id, g.member_count)

        # Initial heartbeat so the dashboard knows we just came up
        self.store.update_health(
            bot_version=BOT_VERSION,
            classifier_name=self.classifier.name,
            messages_processed_total=self.messages_processed,
        )

    async def on_guild_join(self, guild: discord.Guild) -> None:
        """Announce ourselves when joining a new server."""
        logger.info("Joined guild: %s (id=%s)", guild.name, guild.id)
        # Try to send the announcement to the system channel, falling back
        # to the first text channel we have permission to send in
        target = guild.system_channel
        if target is None or not target.permissions_for(guild.me).send_messages:
            target = next(
                (c for c in guild.text_channels
                 if c.permissions_for(guild.me).send_messages),
                None,
            )
        if target is None:
            return

        embed = discord.Embed(
            title="Hate Speech Moderation Bot — now active",
            description=(
                "Hi! I'm a research bot that classifies messages for "
                "hate-speech detection. I read messages in channels I have "
                "access to and log my classifications for moderator review.\n\n"
                "I never delete messages or kick anyone — I only add "
                "reactions on flagged content. Use **/about** for more details."
            ),
            color=discord.Color.blue(),
        )
        try:
            await target.send(embed=embed)
        except Exception as e:
            logger.warning("Could not send join announcement: %s", e)

    async def on_message(self, message: discord.Message) -> None:
        """Classify every non-bot message and act per the policy."""
        # Skip our own messages explicitly even before the bot-author check,
        # for a clear log if anyone wonders why
        if self.user and message.author.id == self.user.id:
            return

        skip, reason = should_skip_message(
            text=message.content,
            author_is_bot=message.author.bot,
        )
        if skip:
            return

        # Classify
        try:
            result = self.classifier.classify(message.content)
        except Exception as e:
            logger.exception("Classifier failed on message %s: %s",
                             message.id, e)
            self.store.update_health(
                bot_version=BOT_VERSION,
                classifier_name=self.classifier.name,
                messages_processed_total=self.messages_processed,
                last_error=f"classify_failed: {e}",
            )
            return

        # Decide what to do
        action = decide_action(result)

        # Log to Supabase first so the decision is recorded even if the
        # reaction step later fails
        try:
            self.store.log_decision(
                message_id=str(message.id),
                user_id=str(message.author.id),
                username=str(message.author),
                channel_id=str(message.channel.id),
                guild_id=str(message.guild.id) if message.guild else "dm",
                message_text=message.content,
                result=result,
                bot_action=action.action_type,
                reaction_emoji=action.reaction_emoji,
            )
        except Exception as e:
            logger.exception("Failed to log decision for message %s: %s",
                             message.id, e)
            # Don't return — still try to add the reaction so the moderator
            # has the user-visible signal even if logging is broken

        # Add reaction if the policy says so
        if action.reaction_emoji is not None:
            try:
                await message.add_reaction(action.reaction_emoji)
            except discord.HTTPException as e:
                logger.warning("Could not add reaction %s to message %s: %s",
                               action.reaction_emoji, message.id, e)

        self.messages_processed += 1

        # Light per-message log for visibility during development
        verdict = "HATE" if result.is_hate_speech else "CLEAN"
        logger.info(
            "[%s] %s -> %s/%s (sev=%s, action=%s, conf=%s)",
            verdict,
            (message.content[:50] + ("…" if len(message.content) > 50 else "")),
            result.category,
            result.severity,
            result.severity,
            action.action_type,
            f"{result.confidence:.3f}" if result.confidence is not None else "—",
        )

    async def _heartbeat_loop(self) -> None:
        """Periodic heartbeat so the dashboard can detect crashed bots."""
        while not self.is_closed():
            try:
                self.store.update_health(
                    bot_version=BOT_VERSION,
                    classifier_name=self.classifier.name,
                    messages_processed_total=self.messages_processed,
                )
            except Exception as e:
                logger.warning("Heartbeat write failed: %s", e)
            await asyncio.sleep(HEARTBEAT_INTERVAL_SECONDS)


def main() -> int:
    token = os.environ.get("DISCORD_BOT_TOKEN")
    if not token:
        logger.error(
            "DISCORD_BOT_TOKEN is not set. Add it to your .env file."
        )
        return 1

    store = SupabaseStore()
    classifier = build_production_classifier()
    bot = ModerationBot(classifier=classifier, store=store)

    logger.info("Connecting to Discord…")
    try:
        bot.run(token, log_handler=None)  # we configured logging ourselves
    except discord.LoginFailure:
        logger.error("Invalid bot token. Re-check DISCORD_BOT_TOKEN in .env.")
        return 1
    except KeyboardInterrupt:
        logger.info("Bot stopped by user.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
