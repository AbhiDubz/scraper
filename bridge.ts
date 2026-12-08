// iMessage bridge: forwards each incoming text to the Python agent's
// /research endpoint and replies with the answer.
//
// Run with:  npm run bridge   (needs server.py running, see README)
import { Spectrum } from "spectrum-ts";
import { imessage } from "spectrum-ts/providers/imessage";

const AGENT_URL = process.env.AGENT_URL ?? "http://localhost:8000/research";

// Optional comma-separated list of sender ids (phone numbers or emails) allowed
// to use the agent. Every message costs Gemini calls, so leaving the line open
// to anyone who has the number is a real cost risk. Empty means allow everyone.
const ALLOWED = new Set(
  (process.env.ALLOWED_SENDERS ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean),
);

// Credentials come from SPECTRUM_PROJECT_ID and SPECTRUM_PROJECT_SECRET.
const app = await Spectrum({
  providers: [imessage.config()],
});

console.log(`Bridge running, forwarding to ${AGENT_URL}`);

for await (const [space, message] of app.messages) {
  if (message.content.type !== "text") continue;

  const sender = message.sender?.id ?? "unknown";
  if (ALLOWED.size > 0 && !ALLOWED.has(sender)) {
    console.log(`Ignored message from ${sender}`);
    continue;
  }

  const question = message.content.text;
  console.log(`[${sender}] ${question}`);

  // A research run takes 20 to 60 seconds; `responding` keeps the typing
  // indicator up for the whole time so the chat does not look dead.
  await space.responding(async () => {
    try {
      const res = await fetch(AGENT_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      });
      if (!res.ok) throw new Error(`agent returned HTTP ${res.status}`);
      const { answer } = (await res.json()) as { answer: string };
      await message.reply(answer);
    } catch (err) {
      console.error(err);
      await message.reply("Sorry, the research agent hit an error. Try again in a bit.");
    }
  });
}
