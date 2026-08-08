import CountUp from "../reactbits/TextAnimations/CountUp/CountUp";

interface StatCardProps {
  label: string;
  value: number;
  hint?: string;
}

export default function StatCard({ label, value, hint }: StatCardProps) {
  return (
    <div className="stat-card">
      <div className="stat-card__label">{label}</div>
      <CountUp to={value} duration={1.2} className="stat-card__value" />
      {hint && <div className="stat-card__hint">{hint}</div>}
    </div>
  );
}
