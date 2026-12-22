
gro=$1

grep -v "Protein" ${gro} |  cut -c 21 | grep -n "^[A-Za-z0-9]$" | cut -d: -f1 > bad_gro_format.txt

while read p_; do

  p=`echo "${p_}+1" | bc -l`
  og_line=`sed -n "${p}p" $gro`
  echo "${og_line}"
  # how long is the first column + first spaces
  lastc=`sed -n "${p}p" $gro | awk '{print $1}' | rev | cut -c 1`
  n1=`sed -n "${p}p" $gro | awk -F '[ ]' '{print $1,$2,$3}' | sed "s/${lastc} /${lastc}/g" | wc -c`
  atom=`sed -n "${p}p" $gro | awk '{print $(NF-3)}' | cut -c 1-2`
  # how many spaces are between the first column and second
  n2_=`sed -n "${p}p" $gro | awk -F "${atom}" '{ n = gsub(/ /, "", $1); print n }'`
  n=`sed -n "${p}p" $gro | awk '{print $1}' | wc -c`
  n=`echo "$n1-$n" | bc -l`
  n2=`echo "$n2_-$n+1" | bc -l`
  
  # how long is the second column 
  n3=`sed -n "${p}p" $gro | awk '{print $2}' | wc -c`
  n4=`echo "$n1+$n2+$n3-1-1" | bc -l`
  n5=`echo "${n4}-${n3}+1" | bc -l`
  elim=`echo "$n4-20" | bc -l`
  
  leftover=`echo "$n2-$elim" | bc -l`
  s1=`sed -n "${p}p" $gro | awk -F '[ ]' '{print $1,$2,$3}' | sed "s/${lastc} /${lastc}/g"`
  s2=`sed -n "${p}p" $gro | cut -c${n5}-`

  if [ ${leftover} -gt 0 ]  ; then
     spacer=`printf '%*s' "$leftover"`
     full_line="${s1}${spacer}${s2}"
  else
     full_line="${s1}${s2}"
  fi

  echo "$full_line"
  echo ""
  sed -i "${p}d" $gro
  sed -i "${p}i '$full_line'" $gro
  
done <bad_gro_format.txt

sed -i "s/'//g" $gro
rm bad_gro_format.txt
