# Syntax recovery of the historical logging helper; original blob preserved in Git.
# No runtime activation or new event types.
def log_cycle(metrics, event):
    print("-" * 60)
    print(f"[📊] Loss {metrics.get('loss')}")
    if event == "victory":
        print("⚔️ Янус наносит удар хаосу")
        print("✨ Получен опыт")
    elif event == "damage":
        print("💥 Янус получает урон")
    elif event == "gradient_explosion":
        print("💀 ВЗРЫВ ГРАДИЕНТОВ")
    print("-" * 60)
