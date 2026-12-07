// Small recursive-descent arithmetic parser. No eval(), Function(), or dynamic code execution.
export function calculate(expression) {
  if (typeof expression !== "string" || expression.length > 200) throw new Error("Выражение должно быть текстом до 200 символов.");
  const tokens = expression.match(/\s*(?:(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?|[()+\-*/%^])\s*/gi);
  if (!tokens || tokens.join("").replace(/\s/g, "") !== expression.replace(/\s/g, "")) {
    throw new Error("Допустимы только числа, скобки и операторы + - * / % ^.");
  }
  const input = tokens.map(token => token.trim()).filter(Boolean);
  let position = 0;
  const peek = () => input[position];
  const take = () => input[position++];
  function primary() {
    const token = take();
    if (token === "(") {
      const value = sum();
      if (take() !== ")") throw new Error("Не закрыта скобка.");
      return value;
    }
    if (token === "+") return primary();
    if (token === "-") return -primary();
    if (!token || !/^(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(token)) throw new Error("Ожидалось число.");
    const value = Number(token);
    if (!Number.isFinite(value)) throw new Error("Число вне допустимого диапазона.");
    return value;
  }
  function power() {
    const left = primary();
    if (peek() === "^") { take(); return left ** power(); }
    return left;
  }
  function product() {
    let value = power();
    while (["*", "/", "%"].includes(peek())) {
      const op = take(), right = power();
      if ((op === "/" || op === "%") && right === 0) throw new Error("Деление на ноль.");
      value = op === "*" ? value * right : op === "/" ? value / right : value % right;
    }
    return value;
  }
  function sum() {
    let value = product();
    while (peek() === "+" || peek() === "-") {
      const op = take(), right = product();
      value = op === "+" ? value + right : value - right;
    }
    return value;
  }
  const result = sum();
  if (position !== input.length) throw new Error("Лишние символы в выражении.");
  if (!Number.isFinite(result) || Math.abs(result) > 1e100) throw new Error("Результат вне допустимого диапазона.");
  return result;
}
