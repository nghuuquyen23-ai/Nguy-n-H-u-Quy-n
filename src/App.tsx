/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect, useRef, useCallback } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import { Play, RotateCcw, Trophy, Target, Cpu, ChevronRight } from 'lucide-react';

// --- Constants ---
const GRID_SIZE = 22; 
const INITIAL_SPEED = 50;
const AI_SPEED = 45; 
const ASPECT_RATIO = 9 / 16;

type Point = { x: number; y: number };
type Direction = 'UP' | 'DOWN' | 'LEFT' | 'RIGHT';

interface BrainMemory {
  qTable: Map<string, number>; // ML State value mapping
  recentMoves: { stateKey: string; moveKey: string }[];
}

// Persisted learning across game sessions in current tab
const snakeBrain: BrainMemory = {
  qTable: new Map(), // Higher = better, Lower = risky
  recentMoves: []
};

// Encode current environment into a unique state key for ML
const encodeState = (head: Point, body: Point[], food: Point): string => {
  // 1. Local Occupancy (3x3 grid around head)
  let localMask = '';
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      if (dx === 0 && dy === 0) continue;
      const p = { x: head.x + dx, y: head.y + dy };
      const blocked = isOutOfBounds(p) || isColliding(p, body) ? '1' : '0';
      localMask += blocked;
    }
  }

  // 2. Relative Food Direction (simplified)
  const dx = food.x - head.x;
  const dy = food.y - head.y;
  const foodDir = `${dx > 0 ? 'R' : dx < 0 ? 'L' : 'C'}${dy > 0 ? 'D' : dy < 0 ? 'U' : 'C'}`;

  // 3. Length phase (early, mid, late)
  const ratio = body.length / (GRID_SIZE * GRID_SIZE);
  const phase = ratio < 0.8 ? 'M' : 'L';

  return `${localMask}|${foodDir}|${phase}`;
};

const DIRECTIONS: Record<Direction, Point> = {
  UP: { x: 0, y: -1 },
  DOWN: { x: 0, y: 1 },
  LEFT: { x: -1, y: 0 },
  RIGHT: { x: 1, y: 0 },
};

const PASTEL_COLORS = [
  '#2dd4bf', // Original Teal
  '#93c5fd', // Pastel Blue
  '#a7f3d0', // Pastel Green
  '#fca5a5', // Pastel Red
  '#fdba74', // Pastel Orange
  '#fde047', // Pastel Yellow
  '#c084fc', // Pastel Purple
];

// --- Utilities ---
const isSamePos = (p1: Point, p2: Point) => p1.x === p2.x && p1.y === p2.y;
const isOutOfBounds = (p: Point) => p.x < 0 || p.x >= GRID_SIZE || p.y < 0 || p.y >= GRID_SIZE;
const isColliding = (p: Point, body: Point[]) => body.some((segment) => isSamePos(p, segment));

// --- AI Pathfinding ---
const getNeighbors = (p: Point): Point[] => {
  return [
    { x: p.x, y: p.y - 1 },
    { x: p.x, y: p.y + 1 },
    { x: p.x - 1, y: p.y },
    { x: p.x + 1, y: p.y },
  ].filter(n => !isOutOfBounds(n));
};

const bfs = (start: Point, target: Point, obstacles: Point[]): Point[] | null => {
  if (isSamePos(start, target)) return [];
  const queue: { pos: Point; path: Point[] }[] = [{ pos: start, path: [] }];
  const visited = new Set<string>();
  visited.add(`${start.x},${start.y}`);
  obstacles.forEach(o => visited.add(`${o.x},${o.y}`));

  let headIdx = 0;
  while (headIdx < queue.length) {
    const { pos, path } = queue[headIdx++];
    
    for (const neighbor of getNeighbors(pos)) {
      if (isSamePos(neighbor, target)) return [...path, neighbor];
      const key = `${neighbor.x},${neighbor.y}`;
      if (!visited.has(key)) {
        visited.add(key);
        queue.push({ pos: neighbor, path: [...path, neighbor] });
      }
    }
  }
  return null;
};

// Advanced Safety Check: Zero-Tolerance for Fragmentation
const isSafe = (nextHead: Point, body: Point[], food: Point): boolean => {
  const willEat = isSamePos(nextHead, food);
  const virtualSnake = willEat ? [nextHead, ...body] : [nextHead, ...body.slice(0, -1)];
  const virtualTail = virtualSnake[virtualSnake.length - 1];
  const virtualBody = virtualSnake.slice(0, -1);
  
  // 1. Accessibility: Must be able to follow own tail
  const pathToTail = bfs(nextHead, virtualTail, virtualBody);
  if (!pathToTail) {
    const space = getAvailableSpace(nextHead, virtualBody);
    if (space < virtualSnake.length * 2) return false;
  }
  
  // 2. Connectivity Check: NO FRAGMENTATION allowed.
  const emptyNeighbors = getNeighbors(nextHead).filter(n => !isColliding(n, virtualBody));
  if (emptyNeighbors.length > 1) {
    const first = emptyNeighbors[0];
    const s1 = getAvailableSpace(first, virtualBody);
    
    for (let i = 1; i < emptyNeighbors.length; i++) {
      const neighbor = emptyNeighbors[i];
      if (!bfs(first, neighbor, virtualBody)) {
        const s2 = getAvailableSpace(neighbor, virtualBody);
        const totalEmpty = (GRID_SIZE * GRID_SIZE) - virtualSnake.length;
        // Zero Tolerance: ANY split that isolates more than 0.5% of board is a FAIL
        if (Math.max(s1, s2) < totalEmpty * 0.995) return false;
      }
    }
  }
  
  return true;
};

// Count available empty space from a point (Flood Fill)
const getAvailableSpace = (start: Point, obstacles: Point[]): number => {
  const queue: Point[] = [start];
  const visited = new Set<string>();
  visited.add(`${start.x},${start.y}`);
  obstacles.forEach(o => visited.add(`${o.x},${o.y}`));
  
  let count = 0;
  let headIdx = 0;
  while (headIdx < queue.length) {
    const p = queue[headIdx++];
    count++;
    if (count > 480) break; // Optimization for GRID_SIZE*GRID_SIZE
    
    for (const n of getNeighbors(p)) {
      const key = `${n.x},${n.y}`;
      if (!visited.has(key)) {
        visited.add(key);
        queue.push(n);
      }
    }
  }
  return count;
};

// Move Scoring Logic: Heuristics for "Grandmaster Strategy"
const getMoveScore = (move: Point, currentSnake: Point[], food: Point, currentDir: Direction): number => {
  const willEat = isSamePos(move, food);
  const virtualSnake = willEat ? [move, ...currentSnake] : [move, ...currentSnake.slice(0, -1)];
  const virtualTail = virtualSnake[virtualSnake.length - 1];
  const virtualBody = virtualSnake.slice(0, -1);

  // 1. Survival filter (Non-negotiable)
  if (!isSafe(move, currentSnake, food)) {
    return -2000000000;
  }

  // Machine Learning: Integrate historic experience
  const stateKey = encodeState(currentSnake[0], virtualBody, food);
  const moveKey = `${move.x},${move.y}`;
  const experienceValue = snakeBrain.qTable.get(`${stateKey}:${moveKey}`) || 0;
  
  let score = experienceValue * 5000000; // Increased weight for ML experience
  const lengthRatio = virtualSnake.length / (GRID_SIZE * GRID_SIZE);
  const space = getAvailableSpace(move, virtualBody);

  // 2. Accessibility & Tail Connectivity
  const pathToTail = bfs(move, virtualTail, virtualBody);
  if (pathToTail) {
    score += 500000000; 
    // Late-game: Force the snake to stay "compacted" near its tail to maintain structure.
    score -= pathToTail.length * (lengthRatio > 0.7 ? 10000 : 1000);
  } else {
    score -= 1000000000; 
  }

  // 3. Apple Pursuit (Strategic hunger)
  const pathToFood = bfs(move, food, virtualBody);
  if (pathToFood) {
    // If safe, go for the apple aggressively to keep the viewer engaged.
    const foodWeight = lengthRatio > 0.8 ? 500 : 200000; 
    score += (20000 - pathToFood.length * 200) * foodWeight;
    if (willEat) score += 2000000000;
  } else {
    const dist = Math.abs(move.x - food.x) + Math.abs(move.y - food.y);
    score -= dist * 200000;
  }

  // 4. Ultra-Packing (Hugging body/walls)
  let hugCount = 0;
  for (const n of getNeighbors(move)) {
    if (isOutOfBounds(n) || isColliding(n, virtualBody)) {
      hugCount++;
    }
  }
  // Massive boost for staying compact in the late game.
  const hugBonus = lengthRatio > 0.6 ? 10000000 : 1000000;
  score += hugCount * hugBonus;

  // 5. Space Integrity
  score += space * (lengthRatio > 0.8 ? 20000000 : 200000);

  // 6. Professional Smoothness
  const prevDir = DIRECTIONS[currentDir];
  if (move.x - currentSnake[0].x === prevDir.x && move.y - currentSnake[0].y === prevDir.y) {
    score += 1000000;
  }

  return score;
};

// Generate a long initial snake that fills ~85% of the grid safely in a serpentine fashion
const generateLongInitialSnake = (): Point[] => {
  const segments: Point[] = [];
  const targetLength = 363; // ~75% of 22x22 grid (484 slots)
  
  // Start from top-left for a clearer start
  let curr = { x: 1, y: 1 };
  for (let i = 0; i < targetLength; i++) {
    segments.push({ ...curr });
    
    // Serpentine winding pattern (Classic S pattern)
    if (curr.y % 2 === 1) {
      if (curr.x < GRID_SIZE - 2) curr.x++;
      else curr.y++;
    } else {
      if (curr.x > 1) curr.x--;
      else curr.y++;
    }
    
    if (curr.y >= GRID_SIZE) break;
  }
  // Reverse so head is segments[0] at a clear moving spot
  return segments.reverse();
};

export default function App() {
  const [snake, setSnake] = useState<Point[]>(generateLongInitialSnake());
  const [food, setFood] = useState<Point>({ x: 1, y: 1 });
  const [direction, setDirection] = useState<Direction>('UP');
  const [isGameOver, setIsGameOver] = useState(false);
  const [isStarted, setIsStarted] = useState(false);
  const [score, setScore] = useState(250);
  const [highScore, setHighScore] = useState(0);
  const [generation, setGeneration] = useState(1);
  const [isEvolving, setIsEvolving] = useState(false);
  const [snakeColor, setSnakeColor] = useState(PASTEL_COLORS[0]);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analysisProgress, setAnalysisProgress] = useState(0);
  const [learningComplete, setLearningComplete] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const gameLoopRef = useRef<number | null>(null);
  const lastUpdateRef = useRef<number>(0);

  const performDeepAnalysis = useCallback(() => {
    if (snakeBrain.recentMoves.length === 0) return;

    // Deep Reinforcement Learning Enhancement
    const iterations = 150; 
    for (let i = 0; i < iterations; i++) {
      snakeBrain.recentMoves.forEach((entry, index) => {
        const reverseIndex = snakeBrain.recentMoves.length - index;
        const depthFactor = reverseIndex / snakeBrain.recentMoves.length;
        const currentVal = snakeBrain.qTable.get(`${entry.stateKey}:${entry.moveKey}`) || 0;
        
        // Massive exponential decay penalty for terminal moves
        const penalty = 5000 * Math.pow(depthFactor, 3);
        snakeBrain.qTable.set(`${entry.stateKey}:${entry.moveKey}`, currentVal - penalty);
      });
    }
  }, []);

  const consolidateKnowledge = useCallback(() => {
    // Evolutionary Step: Sharpen the Q-table by amplifying successful paths 
    // and decaying uncertain ones to focus the brain's "vision"
    for (let [key, value] of snakeBrain.qTable.entries()) {
      if (value > 0) {
        // Amplify rewards for successful patterns
        snakeBrain.qTable.set(key, value * 1.5);
      } else if (value < -1000) {
        // Solidify fatal mistakes
        snakeBrain.qTable.set(key, value * 1.2);
      }
    }
  }, []);

  const spawnFood = useCallback((currentSnake: Point[]) => {
    const head = currentSnake[0];
    const emptySpots: Point[] = [];

    // 1. Scan the entire grid for valid empty spots
    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        const p = { x, y };
        if (!isColliding(p, currentSnake)) {
          emptySpots.push(p);
        }
      }
    }

    // 2. If no empty spots, the grid is full (Victory condition)
    if (emptySpots.length === 0) return;

    // 3. Pick the "best" spot among empty ones to keep the game challenging but fair
    let bestFood = emptySpots[0];
    let maxScore = -Infinity;

    // We still value "openness" and relative distance to the head
    // to avoid spawning exactly in front of the head or in too-tight corners
    // However, we only consider the ACTUAL empty spots found.
    const sampleSize = Math.min(emptySpots.length, 50);
    const shuffled = emptySpots.sort(() => 0.5 - Math.random()).slice(0, sampleSize);

    for (const candidate of shuffled) {
      const dist = Math.abs(candidate.x - head.x) + Math.abs(candidate.y - head.y);
      const neighbors = getNeighbors(candidate);
      const openNeighbors = neighbors.filter(n => !isColliding(n, currentSnake) && !isOutOfBounds(n)).length;
      
      // Score: Prefer spots with more open neighbors, and maintain a decent distance from head
      const score = openNeighbors * 10 - Math.abs(dist - 10); 
      
      if (score > maxScore) {
        maxScore = score;
        bestFood = candidate;
      }
    }
    
    setFood(bestFood);
  }, []);

  useEffect(() => {
    setScore(snake.length);
  }, [snake.length]);

  const moveSnake = useCallback(() => {
    if (isGameOver || !isStarted) return;

    setSnake((prev) => {
      let nextDir = direction;
      const head = prev[0];

      // Evaluation of all possible moves
      let bestStep: Point | null = null;
      const neighbors = getNeighbors(head).filter(n => !isColliding(n, prev.slice(0, -1)));
      
      if (neighbors.length > 0) {
        const scoredMoves = neighbors.map(n => ({
          pos: n,
          score: getMoveScore(n, prev, food, direction)
        }));

        scoredMoves.sort((a, b) => b.score - a.score);
        bestStep = scoredMoves[0].pos;
      }

      if (bestStep) {
        // Record this step for training
        const stateKey = encodeState(head, prev.slice(0, -1), food);
        snakeBrain.recentMoves.push({ 
          stateKey, 
          moveKey: `${bestStep.x},${bestStep.y}` 
        });
        
        // Limit memory to prevent overfitting to very old data
        if (snakeBrain.recentMoves.length > 100) snakeBrain.recentMoves.shift();

        // Survival reward: small positive increment for every safe step
        const currentVal = snakeBrain.qTable.get(`${stateKey}:${bestStep.x},${bestStep.y}`) || 0;
        snakeBrain.qTable.set(`${stateKey}:${bestStep.x},${bestStep.y}`, currentVal + 0.1);

        for (const [d, move] of Object.entries(DIRECTIONS)) {
          if (head.x + move.x === bestStep.x && head.y + move.y === bestStep.y) {
            nextDir = d as Direction;
            break;
          }
        }
      }

      const newHead = bestStep || { 
        x: head.x + DIRECTIONS[nextDir].x, 
        y: head.y + DIRECTIONS[nextDir].y 
      };

      if (isOutOfBounds(newHead) || isColliding(newHead, prev.slice(0, -1))) {
        // Machine Learning: Penalty Backpropagation
        snakeBrain.recentMoves.forEach((entry, index) => {
          const depthFactor = (index + 1) / snakeBrain.recentMoves.length;
          const currentVal = snakeBrain.qTable.get(`${entry.stateKey}:${entry.moveKey}`) || 0;
          snakeBrain.qTable.set(`${entry.stateKey}:${entry.moveKey}`, currentVal - (100 * depthFactor));
        });
        
        setIsGameOver(true);
        setIsAnalyzing(true);
        setAnalysisProgress(0);
        setLearningComplete(false);
        return prev;
      }

      setDirection(nextDir);
      const newSnake = [newHead, ...prev];
      if (isSamePos(newHead, food)) {
        // Machine Learning: Positive Reward
        // Successfully eating an apple reinforces the path taken HEAVILY
        snakeBrain.recentMoves.forEach((entry, idx) => {
          const depthBonus = (idx + 1) / snakeBrain.recentMoves.length;
          const currentVal = snakeBrain.qTable.get(`${entry.stateKey}:${entry.moveKey}`) || 0;
          snakeBrain.qTable.set(`${entry.stateKey}:${entry.moveKey}`, currentVal + (20 * depthBonus));
        });
        spawnFood(newSnake);
      } else {
        newSnake.pop();
      }
      return newSnake;
    });
  }, [direction, food, isGameOver, isStarted, spawnFood]);

  // --- Game Loop ---
  useEffect(() => {
    const loop = (time: number) => {
      if (time - lastUpdateRef.current > AI_SPEED) {
        moveSnake();
        lastUpdateRef.current = time;
      }
      gameLoopRef.current = requestAnimationFrame(loop);
    };

    gameLoopRef.current = requestAnimationFrame(loop);
    return () => {
      if (gameLoopRef.current) cancelAnimationFrame(gameLoopRef.current);
    };
  }, [moveSnake]);

  // --- Rendering ---
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const size = canvas.width / GRID_SIZE;

    // Clear with slight fade effect for "trailers"
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Draw Grid
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.lineWidth = 0.5;
    for (let i = 0; i <= GRID_SIZE; i++) {
      ctx.beginPath(); ctx.moveTo(i * size, 0); ctx.lineTo(i * size, canvas.height); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(0, i * size); ctx.lineTo(canvas.width, i * size); ctx.stroke();
    }

    // Draw Apple Food
    const fx = food.x * size + size/2;
    const fy = food.y * size + size/2;
    const fs = size * 0.4;
    
    ctx.shadowBlur = 15;
    ctx.shadowColor = '#f43f5e';
    
    // Apple Body
    ctx.fillStyle = '#f43f5e';
    ctx.beginPath();
    ctx.arc(fx, fy + 2, fs, 0, Math.PI * 2);
    ctx.fill();
    
    // Apple Leaf
    ctx.fillStyle = '#22c55e';
    ctx.beginPath();
    ctx.ellipse(fx + 2, fy - fs, fs/3, fs/2, Math.PI/4, 0, Math.PI * 2);
    ctx.fill();
    
    ctx.shadowBlur = 0;

    // Draw Snake
    snake.forEach((segment, index) => {
      const isHead = index === 0;
      const isTail = index === snake.length - 1;
      
      const x = segment.x * size;
      const y = segment.y * size;

      if (isHead) {
        ctx.fillStyle = snakeColor;
        ctx.shadowBlur = 15;
        ctx.shadowColor = snakeColor;
        
        ctx.beginPath();
        ctx.roundRect(x + 2, y + 2, size - 4, size - 4, 8);
        ctx.fill();
        ctx.shadowBlur = 0;

        // Eyes
        ctx.fillStyle = 'white';
        const eyeSize = size * 0.15;
        const eyeOffset = size * 0.25;
        
        if (direction === 'UP' || direction === 'DOWN') {
          ctx.beginPath(); ctx.arc(x + eyeOffset, y + size/2, eyeSize, 0, Math.PI*2); ctx.fill();
          ctx.beginPath(); ctx.arc(x + size - eyeOffset, y + size/2, eyeSize, 0, Math.PI*2); ctx.fill();
          ctx.fillStyle = 'black';
          ctx.beginPath(); ctx.arc(x + eyeOffset, y + (direction === 'UP' ? size/2 - 1 : size/2 + 1), eyeSize/2, 0, Math.PI*2); ctx.fill();
          ctx.beginPath(); ctx.arc(x + size - eyeOffset, y + (direction === 'UP' ? size/2 - 1 : size/2 + 1), eyeSize/2, 0, Math.PI*2); ctx.fill();
        } else {
          ctx.beginPath(); ctx.arc(x + size/2, y + eyeOffset, eyeSize, 0, Math.PI*2); ctx.fill();
          ctx.beginPath(); ctx.arc(x + size/2, y + size - eyeOffset, eyeSize, 0, Math.PI*2); ctx.fill();
          ctx.fillStyle = 'black';
          ctx.beginPath(); ctx.arc(x + (direction === 'LEFT' ? size/2 - 1 : size/2 + 1), y + eyeOffset, eyeSize/2, 0, Math.PI*2); ctx.fill();
          ctx.beginPath(); ctx.arc(x + (direction === 'LEFT' ? size/2 - 1 : size/2 + 1), y + size - eyeOffset, eyeSize/2, 0, Math.PI*2); ctx.fill();
        }

        // Tongue
        if (Math.sin(Date.now() / 100) > 0) {
          ctx.strokeStyle = '#fb7185';
          ctx.lineWidth = 2;
          ctx.beginPath();
          const tx = x + size/2;
          const ty = y + size/2;
          if (direction === 'UP') { ctx.moveTo(tx, y); ctx.lineTo(tx, y - 5); }
          else if (direction === 'DOWN') { ctx.moveTo(tx, y + size); ctx.lineTo(tx, y + size + 5); }
          else if (direction === 'LEFT') { ctx.moveTo(x, ty); ctx.lineTo(x - 5, ty); }
          else if (direction === 'RIGHT') { ctx.moveTo(x + size, ty); ctx.lineTo(x + size + 5, ty); }
          ctx.stroke();
        }

      } else {
        // Body segments
        ctx.fillStyle = snakeColor;
        
        const inset = isTail ? 6 : 2.5;
        ctx.beginPath();
        ctx.roundRect(x + inset, y + inset, size - inset*2, size - inset*2, 4);
        ctx.fill();
        
        // Connect segments smoothly
        const prevSeg = snake[index - 1];
        if (prevSeg) {
          ctx.lineWidth = size - inset * 2;
          ctx.strokeStyle = snakeColor;
          ctx.beginPath();
          ctx.moveTo(x + size/2, y + size/2);
          ctx.lineTo(prevSeg.x * size + size/2, prevSeg.y * size + size/2);
          ctx.stroke();
        }
      }
    });
  }, [snake, food, direction]);

  const startGame = () => {
    const initialSnake = generateLongInitialSnake();
    setSnake(initialSnake);
    setScore(initialSnake.length);
    setIsGameOver(false);
    setIsStarted(true);
    setDirection('UP');
    spawnFood(initialSnake);
    setGeneration(prev => prev + 1);
    
    // Pick a new pastel color
    const nextColor = PASTEL_COLORS[Math.floor(Math.random() * PASTEL_COLORS.length)];
    setSnakeColor(nextColor);
  };

  // Deep Learning Analysis Timer (30 seconds)
  useEffect(() => {
    let interval: number;
    if (isAnalyzing && isGameOver) {
      const startTime = Date.now();
      const duration = 30000; 

      interval = window.setInterval(() => {
        const elapsed = Date.now() - startTime;
        const progress = Math.min((elapsed / duration) * 100, 100);
        setAnalysisProgress(progress);

        if (progress >= 100) {
          performDeepAnalysis();
          snakeBrain.recentMoves = [];
          setIsAnalyzing(false);
          setLearningComplete(true);
          window.clearInterval(interval);
        }
      }, 100);
    }
    return () => window.clearInterval(interval);
  }, [isAnalyzing, isGameOver, performDeepAnalysis]);

  // Auto-Restart Logic after Analysis (5 seconds)
  useEffect(() => {
    if (learningComplete && isGameOver) {
      const targetScore = 484;
      if (highScore >= targetScore) return; 

      const timer = window.setTimeout(() => {
        setLearningComplete(false);
        
        // Trigger Evolutionary Leap every 10 generations
        if ((generation + 1) % 10 === 0) {
          setIsEvolving(true);
          consolidateKnowledge(); // Run the heavy consolidation engine
          setTimeout(() => {
            setIsEvolving(false);
            startGame();
          }, 3000); 
        } else {
          startGame();
        }
      }, 5000);
      return () => window.clearTimeout(timer);
    }
  }, [learningComplete, isGameOver, highScore, generation]);

  useEffect(() => {
    if (score > highScore) setHighScore(score);
  }, [score, highScore]);

  return (
    <div className="min-h-screen bg-[#0f172a] text-white font-sans flex items-center justify-center p-4">
      {/* 9:16 Container */}
      <div 
        className="relative bg-[#1e293b] rounded-[40px] border-8 border-[#334155] overflow-hidden shadow-2xl flex flex-col"
        style={{ 
          width: 'min(90vw, 400px)', 
          aspectRatio: ASPECT_RATIO,
          height: 'min(auto, 90vh)'
        }}
      >
        {/* Header Section */}
        <div className="p-8 pt-12 flex flex-col items-center gap-4">
          <motion.div 
            initial={{ opacity: 0, y: -20 }}
            animate={{ opacity: 1, y: 0 }}
            className="flex items-center gap-2 bg-[#0f172a]/50 px-4 py-2 rounded-full border"
            style={{ borderColor: `${snakeColor}33` }}
          >
            <Cpu className="w-4 h-4" style={{ color: snakeColor }} />
            <span className="text-xs font-mono uppercase tracking-widest" style={{ color: `${snakeColor}CC` }}>AI Processing Active</span>
          </motion.div>
          
          <div className="flex justify-between w-full px-4 mt-2">
            <div className="flex flex-col items-center">
              <span className="text-[10px] uppercase tracking-widest text-slate-400 mb-1">Score</span>
              <span className="text-3xl font-bold font-mono tracking-tighter">{score}</span>
            </div>
            <div className="flex flex-col items-center">
              <span className="text-[10px] uppercase tracking-widest text-slate-400 mb-1">Best</span>
              <span className="text-3xl font-bold font-mono tracking-tighter" style={{ color: snakeColor }}>{highScore}</span>
            </div>
          </div>
        </div>

        {/* Game Area (Square) */}
        <div className="flex-1 flex items-center justify-center px-6 relative">
          <div 
            className="relative w-full aspect-square bg-[#0f172a] rounded-2xl border-2 overflow-hidden group"
            style={{ 
              borderColor: `${snakeColor}4D`,
              boxShadow: `0 0 50px ${snakeColor}1A`
            }}
          >
            {/* Scanlines Effect */}
            <div className="absolute inset-0 pointer-events-none z-10 opacity-10 bg-[linear-gradient(rgba(18,16,16,0)_50%,rgba(0,0,0,0.25)_50%),linear-gradient(90deg,rgba(255,0,0,0.06),rgba(0,255,0,0.02),rgba(0,0,128,0.06))] bg-[length:100%_2px,3px_100%]" />
            
            <canvas 
              ref={canvasRef} 
              width={600} 
              height={600} 
              className="w-full h-full"
            />
            
            {/* CRT Glow */}
            <div 
              className="absolute inset-0 pointer-events-none z-20" 
              style={{ boxShadow: `inset 0 0 60px ${snakeColor}26` }}
            />
            
            {/* Overlays */}
            <AnimatePresence>
              {!isStarted && (
                <motion.div 
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="absolute inset-0 bg-slate-900/80 backdrop-blur-sm flex flex-col items-center justify-center p-8 text-center"
                >
                  <motion.div
                    animate={{ scale: [1, 1.05, 1] }}
                    transition={{ repeat: Infinity, duration: 2 }}
                    className="mb-6 p-4 bg-teal-500/10 rounded-full border border-teal-500/20"
                  >
                    <Cpu className="w-12 h-12 text-teal-400" />
                  </motion.div>
                  <h1 className="text-2xl font-bold mb-2 tracking-tight">ZEN SNAKE AI</h1>
                  <p className="text-sm text-slate-400 mb-8 leading-relaxed">
                    Watch the artificial intelligence master the grid with hypnotic precision.
                  </p>
                  <button 
                    onClick={startGame}
                    className="w-full py-4 text-slate-900 font-bold rounded-2xl flex items-center justify-center gap-2 transition-colors"
                    style={{ 
                      backgroundColor: snakeColor,
                      boxShadow: `0 0 20px ${snakeColor}4D`
                    }}
                  >
                    <Play className="w-5 h-5 fill-current" />
                    START ENGINE
                  </button>
                </motion.div>
              )}

              {isGameOver && (
                <motion.div 
                  initial={{ opacity: 0, scale: 0.9 }}
                  animate={{ opacity: 1, scale: 1 }}
                  className="absolute inset-0 bg-slate-900/95 backdrop-blur-md flex flex-col items-center justify-center p-8 text-center"
                >
                  <div className="mb-4 p-4 bg-rose-500/10 rounded-full border border-rose-500/20">
                    <RotateCcw className="w-12 h-12 text-rose-400" />
                  </div>
                  <h2 className="text-2xl font-bold mb-1 tracking-tight text-white">CRITICAL FAILURE</h2>
                  <p className="text-sm text-rose-300/70 mb-6 uppercase tracking-widest font-mono">System Integrity Compromised</p>
                  
                  <div className="mb-6 p-4 bg-black/30 rounded-xl border border-white/5 w-full">
                    <div className="flex justify-between items-center text-xs text-slate-400 uppercase tracking-widest mb-1">
                      <span>Neural Coverage</span>
                      <span className="text-rose-400">{Math.round((score / (GRID_SIZE * GRID_SIZE)) * 100)}%</span>
                    </div>
                    <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
                      <motion.div 
                        initial={{ width: 0 }}
                        animate={{ width: `${(score / (GRID_SIZE * GRID_SIZE)) * 100}%` }}
                        className="h-full bg-rose-500"
                      />
                    </div>
                  </div>

                  {isAnalyzing ? (
                    <div className="w-full mb-6">
                      <div className="flex justify-between items-center mb-2 px-1">
                        <span className="text-[10px] text-teal-400 font-mono uppercase animate-pulse">Deep Brain Analysis Underway...</span>
                        <span className="text-[10px] text-slate-500 font-mono">{Math.floor(analysisProgress)}%</span>
                      </div>
                      <div className="h-1 w-full bg-slate-800 rounded-full overflow-hidden">
                        <div 
                          className="h-full bg-teal-500 transition-all duration-100 ease-linear"
                          style={{ width: `${analysisProgress}%` }}
                        />
                      </div>
                      <p className="mt-4 text-[9px] text-slate-500 italic leading-relaxed">
                        Retracing fatal neural pathways... Reinforcing error boundaries... Memory consolidation active.
                      </p>
                    </div>
                  ) : (
                    <div className="w-full mb-8">
                      {learningComplete ? (
                        <div className="py-3 bg-teal-500/10 rounded-xl border border-teal-400/20 mb-4 px-4">
                           <p className="text-[10px] text-teal-400 font-mono uppercase tracking-[0.2em] mb-2">
                             [ ANALYSIS COMPLETE ]
                           </p>
                           {highScore >= 484 ? (
                             <p className="text-[9px] text-amber-400 font-mono uppercase">
                               PERFECT SCORE (484). DOMINATION COMPLETE.
                             </p>
                           ) : (
                             <p className="text-[9px] text-teal-300/60 font-mono uppercase">
                               Auto-Reinitializing in 5s...
                             </p>
                           )}
                        </div>
                      ) : (
                         <p className="text-[10px] text-teal-400/60 mb-6 font-mono uppercase tracking-[0.2em] italic">Awaiting Next Epoch</p>
                      )}
                      
                      <button 
                        onClick={startGame}
                        className="w-full py-4 text-slate-900 font-bold rounded-2xl flex items-center justify-center gap-2 transition-transform hover:scale-[1.02] active:scale-[0.98]"
                        style={{ 
                          backgroundColor: snakeColor,
                          boxShadow: `0 0 20px ${snakeColor}4D`
                        }}
                      >
                        <RotateCcw className="w-5 h-5" />
                        REINITIALIZE
                      </button>
                    </div>
                  )}
                </motion.div>
              )}
            </AnimatePresence>

            {/* Evolution Overlay */}
            <AnimatePresence>
              {isEvolving && (
                <motion.div 
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  className="absolute inset-0 z-50 bg-[#0f172a] flex flex-col items-center justify-center p-8"
                >
                  <Cpu className="w-16 h-16 text-teal-400 animate-spin-slow mb-6" />
                  <h3 className="text-xl font-bold text-white mb-2 tracking-tighter">EVOLUTIONARY LEAP</h3>
                  <p className="text-[10px] text-teal-400/60 font-mono uppercase tracking-[0.3em] mb-8">Generation {generation} → {generation + 1}</p>
                  <div className="w-full h-1 bg-slate-800 rounded-full overflow-hidden mb-4">
                    <motion.div 
                      initial={{ width: 0 }}
                      animate={{ width: "100%" }}
                      transition={{ duration: 3 }}
                      className="h-full bg-teal-500"
                    />
                  </div>
                  <p className="text-[9px] text-slate-500 italic text-center">
                    Compiling sub-neural patterns... 10 generations of data integrated. Optimizing Hamiltonian pathing subroutines.
                  </p>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>

        {/* Footer Info */}
        <div className="p-8 pb-12 flex flex-col gap-6">
          <div className="grid grid-cols-2 gap-4">
            <div className="bg-[#0f172a]/50 p-4 rounded-3xl border border-white/5 flex flex-col gap-1 items-center">
              <Trophy className="w-4 h-4 text-amber-400 mb-1" />
              <span className="text-[10px] uppercase tracking-widest text-slate-500">Generation</span>
              <span className="text-lg font-bold font-mono tracking-tighter text-amber-200">{generation}</span>
            </div>
            <div className="bg-[#0f172a]/50 p-4 rounded-3xl border border-white/5 flex flex-col gap-1 items-center">
              <Target className="w-4 h-4 mb-1" style={{ color: snakeColor }} />
              <span className="text-[10px] uppercase tracking-widest text-slate-500">ML Engine</span>
              <span className="text-lg font-bold font-mono tracking-tighter" style={{ color: snakeColor }}>Q-Learning</span>
            </div>
          </div>

          <div className="bg-[#0f172a]/50 p-6 rounded-3xl border border-white/5 space-y-4">
             <div className="flex justify-between items-center">
                <span className="text-xs text-slate-400 font-medium italic">Auto-Hone Mode</span>
                <div 
                  className="w-10 h-6 rounded-full flex items-center px-1"
                  style={{ 
                    backgroundColor: snakeColor,
                    boxShadow: `0 0 10px ${snakeColor}66`
                  }}
                >
                   <div className="w-4 h-4 bg-white rounded-full ml-auto" />
                </div>
             </div>
             <p className="text-[10px] text-slate-500 leading-normal uppercase tracking-wider text-center">
                The neural pathfinder optimizes for grid coverage and collision avoidance in real-time.
             </p>
          </div>
        </div>

        {/* Decorative elements */}
        <div className="absolute top-2 left-1/2 -translate-x-1/2 w-24 h-6 bg-[#0f172a] rounded-b-3xl border-x-2 border-b-2 border-[#334155]" />
      </div>
    </div>
  );
}
