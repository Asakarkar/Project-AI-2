import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const palette = ["#426b3b", "#86a276", "#b6c8a9", "#d9e2d1", "#d5a35d", "#8ba6a2"];

function ChartEmpty({ text }: { text: string }) {
  return (
    <div className="flex h-full min-h-[220px] items-center justify-center rounded-xl bg-[#fafbf8] px-5 text-center text-[11px] leading-5 text-slate-400">
      {text}
    </div>
  );
}

export function SpeciesChart({
  data,
  demo = false,
}: {
  data?: Record<string, number>;
  demo?: boolean;
}) {
  const rows = Object.entries(data ?? {})
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 7);
  if (!rows.length) return <ChartEmpty text="Species counts appear after dataset analysis." />;
  return (
    <div className="h-[255px] w-full">
      {demo && <div className="chart-watermark">DEMO DATA</div>}
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 2, right: 12, left: 4, bottom: 0 }}>
          <CartesianGrid horizontal={false} stroke="#edf0eb" />
          <XAxis type="number" hide />
          <YAxis
            type="category"
            dataKey="name"
            axisLine={false}
            tickLine={false}
            width={86}
            tick={{ fill: "#738078", fontSize: 10 }}
          />
          <Tooltip
            cursor={{ fill: "#f5f7f2" }}
            contentStyle={{ border: "1px solid #e8ede5", borderRadius: 12, fontSize: 11 }}
            formatter={(value: number) => [value.toLocaleString(), "Images"]}
          />
          <Bar dataKey="count" fill="#426b3b" radius={[0, 6, 6, 0]} barSize={16} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function DomainChart({
  data,
  demo = false,
}: {
  data?: Record<string, number>;
  demo?: boolean;
}) {
  const rows = Object.entries(data ?? {}).map(([name, value]) => ({ name, value }));
  if (!rows.length) return <ChartEmpty text="Day/night distribution is not available yet." />;
  return (
    <div className="relative h-[255px] w-full">
      {demo && <div className="chart-watermark">DEMO DATA</div>}
      <ResponsiveContainer width="100%" height="100%">
        <PieChart>
          <Pie
            data={rows}
            dataKey="value"
            nameKey="name"
            innerRadius={66}
            outerRadius={91}
            paddingAngle={4}
            stroke="none"
          >
            {rows.map((entry, index) => (
              <Cell key={entry.name} fill={palette[index % palette.length]} />
            ))}
          </Pie>
          <Tooltip
            contentStyle={{ border: "1px solid #e8ede5", borderRadius: 12, fontSize: 11 }}
            formatter={(value: number) => [value.toLocaleString(), "Images"]}
          />
          <Legend
            verticalAlign="bottom"
            iconType="circle"
            iconSize={7}
            wrapperStyle={{ fontSize: 10, color: "#738078" }}
          />
        </PieChart>
      </ResponsiveContainer>
      <div className="pointer-events-none absolute inset-x-0 top-[43%] -translate-y-1/2 text-center">
        <div className="text-[21px] font-semibold tracking-tight text-ink">
          {rows.reduce((sum, item) => sum + item.value, 0).toLocaleString()}
        </div>
        <div className="text-[9px] uppercase tracking-[0.13em] text-slate-400">images</div>
      </div>
    </div>
  );
}

export function MetricsBarChart({
  data,
  keys,
  xKey,
  demo = false,
}: {
  data: Array<Record<string, unknown>>;
  keys: Array<{ key: string; label: string; color: string }>;
  xKey: string;
  demo?: boolean;
}) {
  const useful = data.filter((row) =>
    keys.some((metric) => typeof row[metric.key] === "number" && Number.isFinite(row[metric.key])),
  );
  if (!useful.length) return <ChartEmpty text="No comparable measured results are available." />;
  return (
    <div className="relative h-[290px] w-full">
      {demo && <div className="chart-watermark">DEMO DATA</div>}
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={useful} margin={{ top: 8, right: 12, left: 0, bottom: 12 }}>
          <CartesianGrid stroke="#edf0eb" vertical={false} />
          <XAxis
            dataKey={xKey}
            axisLine={false}
            tickLine={false}
            tick={{ fill: "#738078", fontSize: 9 }}
          />
          <YAxis
            domain={[0, 1]}
            axisLine={false}
            tickLine={false}
            tick={{ fill: "#9aa59d", fontSize: 9 }}
            tickFormatter={(value: number) => `${Math.round(value * 100)}%`}
            width={36}
          />
          <Tooltip
            contentStyle={{ border: "1px solid #e8ede5", borderRadius: 12, fontSize: 11 }}
            formatter={(value: number, name: string) => [`${(value * 100).toFixed(1)}%`, name]}
          />
          <Legend wrapperStyle={{ fontSize: 10, color: "#738078" }} />
          {keys.map((metric) => (
            <Bar
              key={metric.key}
              dataKey={metric.key}
              name={metric.label}
              fill={metric.color}
              radius={[4, 4, 0, 0]}
              maxBarSize={28}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export type CurveSeries = {
  run: string;
  tag: string;
  points: Array<{ step: number; value: number }>;
};

export function TrainingCurveChart({
  series,
  tag,
}: {
  series: CurveSeries[];
  tag?: string;
}) {
  const selected = series.filter((item) => !tag || item.tag === tag);
  if (!selected.length) {
    return <ChartEmpty text="No TensorBoard scalar series are available for this run." />;
  }
  const steps = Array.from(new Set(selected.flatMap((item) => item.points.map((point) => point.step)))).sort((a, b) => a - b);
  const rows = steps.map((step) => {
    const row: Record<string, number | string> = { step };
    selected.forEach((item, index) => {
      const point = item.points.find((entry) => entry.step === step);
      if (point) row[`series_${index}`] = point.value;
    });
    return row;
  });
  const colors = ["#426b3b", "#d19a4a", "#547d9b", "#9d715c", "#8f82b4", "#55948b"];
  return (
    <div className="h-[280px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
          <CartesianGrid stroke="#edf0eb" vertical={false} />
          <XAxis dataKey="step" axisLine={false} tickLine={false} tick={{ fill: "#738078", fontSize: 9 }} />
          <YAxis axisLine={false} tickLine={false} tick={{ fill: "#9aa59d", fontSize: 9 }} width={40} />
          <Tooltip contentStyle={{ border: "1px solid #e8ede5", borderRadius: 12, fontSize: 10 }} />
          <Legend wrapperStyle={{ fontSize: 9, color: "#738078" }} />
          {selected.map((item, index) => (
            <Line
              key={`${item.run}-${item.tag}`}
              type="monotone"
              dataKey={`series_${index}`}
              name={`${item.run} · ${item.tag}`}
              stroke={colors[index % colors.length]}
              dot={false}
              strokeWidth={2}
              connectNulls
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

