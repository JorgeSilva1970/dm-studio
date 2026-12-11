# push.ps1 — Faz add, commit e push para o GitHub
# Uso: .\push.ps1 "mensagem do commit"
# Se não passar mensagem, pede no terminal.

param(
    [string]$Mensagem = ""
)

Set-Location $PSScriptRoot

# Verificar se há algo para commitar
$status = git status --porcelain
if (-not $status) {
    Write-Host "Nada para commitar — repositório limpo." -ForegroundColor Yellow
    exit 0
}

# Pedir mensagem se não foi passada como argumento
if (-not $Mensagem) {
    $Mensagem = Read-Host "Mensagem do commit"
}
if (-not $Mensagem) {
    Write-Host "Mensagem em falta. Operação cancelada." -ForegroundColor Red
    exit 1
}

# Mostrar o que vai ser incluído
Write-Host "`nFicheiros a commitar:" -ForegroundColor Cyan
git status --short

# Add, commit e push
git add .
if (-not $?) { Write-Host "Erro no git add." -ForegroundColor Red; exit 1 }

git commit -m $Mensagem
if (-not $?) { Write-Host "Erro no git commit." -ForegroundColor Red; exit 1 }

git push origin main
if (-not $?) { Write-Host "Erro no git push." -ForegroundColor Red; exit 1 }

Write-Host "`nPush concluído com sucesso!" -ForegroundColor Green
