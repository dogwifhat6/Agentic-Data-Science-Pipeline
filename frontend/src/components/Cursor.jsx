export default function Cursor({ variant = "block" }) {
  return <span className={variant === "block" ? "cursor-block" : "cursor-underscore"} aria-hidden="true" />;
}
