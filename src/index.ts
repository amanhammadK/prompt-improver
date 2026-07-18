#!/usr/bin/env node

interface PromptAnalysis {
  original: string;
  improved: string;
  clarity: number;
  specificity: number;
  actionability: number;
  suggestions: string[];
}

function improve(prompt: string): PromptAnalysis {
  const suggestions: string[] = [];
  let improved = prompt;
  if (prompt.length < 20) { suggestions.push("Add more context and details"); improved += " with specific examples and desired output format."; }
  if (!prompt.includes("?")) { suggestions.push("Consider phrasing as a question for clarity"); }
  if (!prompt.includes("format")) { suggestions.push("Specify output format (JSON, list, summary)"); improved += " Return the result as structured JSON."; }
  improved = improved.charAt(0).toUpperCase() + improved.slice(1);
  if (!improved.endsWith(".")) improved += ".";
  return { original: prompt, improved, clarity: 7, specificity: 6, actionability: 8, suggestions };
}

const prompt = process.argv[2] || "summarize text";
console.log(JSON.stringify(improve(prompt), null, 2));
