import { useState, type FormEvent } from "react";

import { sendFeedback, type FeedbackTarget } from "./api";

type Rating = "up" | "down";
type SaveState =
  { kind: "idle" | "saving" | "saved" } | { kind: "error"; message: string };

function message(error: unknown): string {
  return error instanceof Error ? error.message : "Could not save feedback.";
}

function useFeedback(requestId: string, target: FeedbackTarget) {
  const [rating, setRating] = useState<Rating | null>(null);
  const [save, setSave] = useState<SaveState>({ kind: "idle" });

  async function submit(next: Rating, comment?: string) {
    setRating(next);
    setSave({ kind: "saving" });
    try {
      await sendFeedback({
        ...target,
        request_id: requestId,
        rating: next,
        comment: comment?.trim() ? comment.trim() : null,
      });
      setSave({ kind: "saved" });
    } catch (error) {
      setSave({ kind: "error", message: message(error) });
    }
  }

  return { rating, save, submit };
}

function SaveStatus({ save }: { save: SaveState }) {
  if (save.kind === "idle") return null;
  if (save.kind === "error")
    return (
      <span role="alert" className="feedback-status inline-error">
        {save.message}
      </span>
    );
  return (
    <span role="status" className="feedback-status">
      {save.kind === "saving" ? "Saving…" : "Saved"}
    </span>
  );
}

/** Thumbs up or down on a whole answer, with an optional comment. */
export function AnswerFeedback({ requestId }: { requestId?: string | null }) {
  if (!requestId) return null;
  return <AnswerFeedbackForm key={requestId} requestId={requestId} />;
}

function AnswerFeedbackForm({ requestId }: { requestId: string }) {
  const { rating, save, submit } = useFeedback(requestId, { target: "answer" });
  const [comment, setComment] = useState("");

  function saveComment(event: FormEvent) {
    event.preventDefault();
    if (rating) void submit(rating, comment);
  }

  return (
    <section className="feedback" aria-label="Rate this answer">
      <div className="feedback-row">
        <span>Was this answer right?</span>
        <button
          type="button"
          className="feedback-button"
          aria-pressed={rating === "up"}
          onClick={() => void submit("up", comment)}
        >
          👍 Yes
        </button>
        <button
          type="button"
          className="feedback-button wrong"
          aria-pressed={rating === "down"}
          onClick={() => void submit("down", comment)}
        >
          👎 No
        </button>
        <SaveStatus save={save} />
      </div>
      {rating && (
        <form className="feedback-comment" onSubmit={saveComment}>
          <label htmlFor={`feedback-${requestId}`}>
            {rating === "down"
              ? "What was wrong? (optional)"
              : "Comment (optional)"}
          </label>
          <textarea
            id={`feedback-${requestId}`}
            value={comment}
            maxLength={2000}
            rows={2}
            onChange={(event) => setComment(event.target.value)}
          />
          <button type="submit" className="refresh-button">
            Save comment
          </button>
        </form>
      )}
    </section>
  );
}

/** Small correct / wrong marks for one statement or comparison cell. */
export function ClaimFeedback({
  requestId,
  target,
  label,
}: {
  requestId?: string | null;
  target: Exclude<FeedbackTarget, { target: "answer" }>;
  label: string;
}) {
  if (!requestId) return null;
  return (
    <ClaimFeedbackButtons
      key={requestId}
      requestId={requestId}
      target={target}
      label={label}
    />
  );
}

function ClaimFeedbackButtons({
  requestId,
  target,
  label,
}: {
  requestId: string;
  target: Exclude<FeedbackTarget, { target: "answer" }>;
  label: string;
}) {
  const { rating, save, submit } = useFeedback(requestId, target);
  const [note, setNote] = useState("");
  const short = label.length > 60 ? `${label.slice(0, 57)}…` : label;

  return (
    <span className="claim-feedback">
      <button
        type="button"
        className="claim-mark"
        aria-pressed={rating === "up"}
        aria-label={`Mark correct: ${short}`}
        title="Correct"
        onClick={() => void submit("up")}
      >
        ✓
      </button>
      <button
        type="button"
        className="claim-mark wrong"
        aria-pressed={rating === "down"}
        aria-label={`Mark wrong: ${short}`}
        title="Wrong"
        onClick={() => void submit("down", note)}
      >
        ✗
      </button>
      {rating === "down" && (
        <form
          className="claim-note"
          onSubmit={(event) => {
            event.preventDefault();
            void submit("down", note);
          }}
        >
          <input
            aria-label={`What is wrong: ${short}`}
            placeholder="What is wrong? (optional)"
            value={note}
            maxLength={2000}
            onChange={(event) => setNote(event.target.value)}
          />
          <button type="submit" className="refresh-button">
            Save
          </button>
        </form>
      )}
      <SaveStatus save={save} />
    </span>
  );
}
