#!/usr/bin/env bash
# Tests for tools/gates.sh, with cargo stubbed: the harness's job is to turn
# "cargo exited 0 but nothing ran" into a failure, and that logic must not
# need a real build to check. Run: bash tools/gates-test.sh
set -uo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
unset MUMMU_OLMOE_GGUF_PATH MUMMU_LLAMA_SERVER
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fails=0

cat > "$work/cargo-stub" <<'EOF'
#!/usr/bin/env bash
echo called >> "$STUB_MARKER"
case "${STUB_MODE:-pass}" in
	pass) echo "test result: ok. 1 passed; 0 failed; 0 ignored" ;;
	skip)
		echo "skipped: set MUMMU_OLMOE_GGUF_PATH to the gguf"
		echo "test result: ok. 1 passed; 0 failed; 0 ignored"
		;;
	zero) echo "test result: ok. 0 passed; 0 failed; 3 ignored" ;;
	fail)
		echo "test result: FAILED. 0 passed; 1 failed; 0 ignored"
		exit 101
		;;
esac
EOF
chmod +x "$work/cargo-stub"
touch "$work/model.gguf" "$work/llama-server"

check() { # name, want (ok|fail), then env assignments + gates args via env
	local name=$1 want=$2 got
	shift 2
	rm -f "$work/marker"
	if env CARGO="$work/cargo-stub" STUB_MARKER="$work/marker" "$@" \
		bash "$here/tools/gates.sh" "${MODE:-hosted}" > "$work/out" 2>&1; then
		got=ok
	else
		got=fail
	fi
	if [ "$got" = "$want" ]; then
		echo "ok: $name"
	else
		echo "FAIL: $name (wanted $want, got $got)" >&2
		cat "$work/out" >&2
		fails=$((fails + 1))
	fi
}

MODE=hosted check "hosted legs pass when cargo passes" ok STUB_MODE=pass
MODE=hosted check "zero tests passed is a failure, not a pass" fail STUB_MODE=zero
MODE=hosted check "a cargo failure fails the harness" fail STUB_MODE=fail
MODE=hosted check "a skip line fails even a hosted leg" fail STUB_MODE=skip

# Full without fixtures must refuse before cargo is ever invoked.
MODE=full check "full without fixtures refuses" fail STUB_MODE=pass
if [ -e "$work/marker" ]; then
	echo "FAIL: full without fixtures still invoked cargo" >&2
	fails=$((fails + 1))
else
	echo "ok: full without fixtures never invoked cargo"
fi

MODE=full check "full passes when every leg runs" ok STUB_MODE=pass \
	MUMMU_OLMOE_GGUF_PATH="$work/model.gguf" MUMMU_LLAMA_SERVER="$work/llama-server"
MODE=full check "full fails when a leg skips its fixture" fail STUB_MODE=skip \
	MUMMU_OLMOE_GGUF_PATH="$work/model.gguf" MUMMU_LLAMA_SERVER="$work/llama-server"
MODE=full check "full refuses a fixture path that is not a file" fail STUB_MODE=pass \
	MUMMU_OLMOE_GGUF_PATH="$work/absent.gguf" MUMMU_LLAMA_SERVER="$work/llama-server"

[ "$fails" -eq 0 ] || { echo "gates-test: $fails failure(s)" >&2; exit 1; }
echo "gates-test: all checks passed"
