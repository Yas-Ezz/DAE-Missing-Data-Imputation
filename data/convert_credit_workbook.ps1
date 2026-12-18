# Export the UCI worksheet to the loader's CSV schema using Windows ACE.
$ErrorActionPreference = 'Stop'
$source = Join-Path $PSScriptRoot 'raw/default of credit card clients.xls'
$destination = Join-Path $PSScriptRoot 'raw/credit_card_from_xls.csv'
if (Test-Path -LiteralPath $destination) {
    throw "Derived file already exists at $destination."
}
$temporary = "$destination.$([guid]::NewGuid()).tmp"
$provider = "Provider=Microsoft.ACE.OLEDB.12.0;Data Source=$source;Extended Properties='Excel 8.0;HDR=NO;IMEX=1';Mode=Read"
$connection = [System.Data.OleDb.OleDbConnection]::new($provider)
$culture = [Globalization.CultureInfo]::InvariantCulture
$header = @('ID') + @(1..23 | ForEach-Object { "X$_" }) + @('Y')
$featureHeader = 'ID,LIMIT_BAL,SEX,EDUCATION,MARRIAGE,AGE,PAY_0,PAY_2,PAY_3,PAY_4,PAY_5,PAY_6,BILL_AMT1,BILL_AMT2,BILL_AMT3,BILL_AMT4,BILL_AMT5,BILL_AMT6,PAY_AMT1,PAY_AMT2,PAY_AMT3,PAY_AMT4,PAY_AMT5,PAY_AMT6,default payment next month'
try {
    $connection.Open()
    $command = $connection.CreateCommand()
    $command.CommandText = 'SELECT * FROM [Data$]'
    $reader = $command.ExecuteReader()
    try {
        $row = New-Object object[] 25
        if ($reader.FieldCount -ne 25 -or -not $reader.Read()) { throw 'Unexpected worksheet shape.' }
        $null = $reader.GetValues($row)
        if (($row -join ',') -cne (',' + (($header | Select-Object -Skip 1) -join ','))) {
            throw 'Unexpected worksheet variable header.'
        }
        if (-not $reader.Read()) { throw 'Missing worksheet feature header.' }
        $null = $reader.GetValues($row)
        if (($row -join ',') -cne $featureHeader) { throw 'Unexpected worksheet feature header.' }
        $writer = [IO.StreamWriter]::new($temporary, $false, [Text.UTF8Encoding]::new($false))
        try {
            $writer.NewLine = "`n"
            $writer.WriteLine(($header -join ','))
            $count = 0
            while ($reader.Read()) {
                $null = $reader.GetValues($row)
                $count++
                $fields = foreach ($value in $row) {
                    if ($value -is [DBNull]) { '' }
                    else {
                        $number = [long]::Parse([Convert]::ToString($value, $culture), $culture)
                        $number.ToString($culture)
                    }
                }
                if ($fields[0] -ne "$count") { throw "Unexpected ID on data row $count." }
                $writer.WriteLine(($fields -join ','))
            }
            if ($count -ne 30000) { throw "Expected 30000 data rows, received $count." }
        } finally { $writer.Dispose() }
    } finally { $reader.Dispose() }
    [IO.File]::Move($temporary, $destination)
} finally {
    $connection.Dispose()
    if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
}
