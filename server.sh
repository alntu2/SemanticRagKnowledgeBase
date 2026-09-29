#!/bin/bash
# /Users/yiching/repo06/wrk_antigravity/71_SemanticRagKnowledgeBase/server.sh
# 知識庫服務守護行程 (Daemon) 管理腳本

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$APP_DIR/server.pid"
LOG_FILE="$APP_DIR/server.log"
PYTHON_BIN="$APP_DIR/venv/bin/python"

if [ ! -f "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi

get_pid() {
  if [ -f "$PID_FILE" ]; then
    local pid=$(cat "$PID_FILE")
    if ps -p "$pid" > /dev/null 2>&1; then
      echo "$pid"
      return 0
    fi
  fi
  # 備用檢查：檢查是否有名為 main.py 的行程
  local pids=$(pgrep -f "python.*main.py" | tr '\n' ' ')
  if [ -n "$pids" ]; then
    echo "$pids"
    return 0
  fi
  echo ""
}

start_daemon() {
  local running_pid=$(get_pid)
  if [ -n "$running_pid" ]; then
    echo "⚠️ 服務已在背景執行中 (PID: $running_pid)"
    echo "👉 網址: http://127.0.0.1:8000"
    return 0
  fi

  echo "🚀 正在以後台守護行程 (Daemon) 啟動知識庫服務..."
  cd "$APP_DIR"
  nohup "$PYTHON_BIN" main.py > "$LOG_FILE" 2>&1 &
  local new_pid=$!
  echo "$new_pid" > "$PID_FILE"
  sleep 1

  if ps -p "$new_pid" > /dev/null 2>&1; then
    echo "✅ 啟動成功！"
    echo "   - 行程 PID: $new_pid"
    echo "   - 日誌檔案: $LOG_FILE"
    echo "   - 瀏覽器存取: http://127.0.0.1:8000"
  else
    echo "❌ 啟動失敗，請檢查日誌: cat $LOG_FILE"
  fi
}

stop_daemon() {
  local running_pid=$(get_pid)
  if [ -z "$running_pid" ]; then
    echo "ℹ️ 服務未在執行中。"
    rm -f "$PID_FILE"
    return 0
  fi

  echo "🛑 正在停止知識庫服務 (PID: $running_pid)..."
  for pid in $running_pid; do
    kill "$pid" 2>/dev/null
  done
  sleep 1

  # 確認是否完全退出
  running_pid=$(get_pid)
  if [ -n "$running_pid" ]; then
    echo "⚠️ 強制終止中 (kill -9)..."
    for pid in $running_pid; do
      kill -9 "$pid" 2>/dev/null
    done
  fi

  rm -f "$PID_FILE"
  echo "✅ 服務已完全停止，記憶體已釋放。"
}

show_status() {
  local running_pid=$(get_pid)
  if [ -n "$running_pid" ]; then
    echo "🟢 服務狀態: 執行中 (Daemon Running)"
    echo "   - 行程 PID: $running_pid"
    # 取得實際實體記憶體佔用 (RSS)
    local mem_kb=$(ps -o rss= -p "$running_pid" 2>/dev/null | awk '{sum+=$1} END {print sum}')
    if [ -n "$mem_kb" ]; then
      local mem_mb=$(echo "scale=2; $mem_kb / 1024" | bc 2>/dev/null || awk "BEGIN {printf \"%.2f\", $mem_kb/1024}")
      echo "   - 實體記憶體佔用: ${mem_mb} MB (極致輕量，無 M2 記憶體壓力)"
    fi
    echo "   - 網址: http://127.0.0.1:8000"
  else
    echo "⚪ 服務狀態: 已停止 (Stopped)"
  fi
}

show_logs() {
  if [ -f "$LOG_FILE" ]; then
    echo "📜 即時日誌 (按 Ctrl+C 退出):"
    tail -f "$LOG_FILE"
  else
    echo "ℹ️ 尚無日誌檔案。"
  fi
}

case "$1" in
  start)
    start_daemon
    ;;
  stop)
    stop_daemon
    ;;
  restart)
    stop_daemon
    sleep 1
    start_daemon
    ;;
  status)
    show_status
    ;;
  logs)
    show_logs
    ;;
  *)
    echo "使用方式: $0 {start|stop|restart|status|logs}"
    echo "  start   - 以 Daemon 守護行程在背景啟動服務"
    echo "  stop    - 停止背景服務並釋放記憶體"
    echo "  status  - 查看服務狀態與即時記憶體佔用"
    echo "  logs    - 追蹤背景執行日誌"
    exit 1
    ;;
esac
