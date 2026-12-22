          

# Author: C. Stephens
# EST: 09/18/2024
# PURPOSE: take an input pdb or gro file
#          and align an atom selection to the
#          Y principal axis orients the protein in Z.

input_name=$1

basename="${input_name%.*}"
ext="${input_name##*.}"

echo "${basename} ${ext}"

# this is for TMEM16A
declare -a princ_align=(
'"Protein" & r 699-720 & a CA'
)

cnt=0

# make sure it's aligned to the priciple axis
gmx make_ndx -f ${input_name} -o temp.ndx << EOF
          del 2-25
          ${princ_align[$cnt]}
          name 2 alignsel
          q
EOF

gmx editconf -f ${input_name} -o temp.gro -princ 1 -n temp.ndx << EOF
          2 
          2
          0
EOF

if [ "${ext}" != "gro" ] ; then
	gmx editconf -f ${input_name} -o temp.pdb -princ 1 -n temp.ndx << EOF
          2 
          2
          0
EOF
fi	


res2=`echo ${princ_align[$cnt]} | cut -d'-' -f2 | grep -o '[0-9]*'`
z1=`grep BB temp.gro | grep -E " $res1[A-Za-z]" | head -1 | awk '{print $NF}'`
z2=`grep BB temp.gro | grep -E " $res2[A-Za-z]" | head -1 | awk '{print $NF}'`

ordercheck=`echo "$z2 > $z1" | bc -l` # this will actually flip them the right way
if [ ${ordercheck} -eq 1 ] ; then
	echo "this system is fine"

	if [ "${ext}" != "gro" ] ; then
		mv temp.pdb ${basename}_.${ext}
	else
	       	mv temp.gro ${basename}_.${ext}	
	fi
else
	echo "this system needs to be flipped in z"
	gmx editconf -f "temp.${ext}" -o "${basename}_.${ext}" -rotate 180 0 0 -center 0 0 0

	rm "temp.${ext}"
fi

rm temp.gro temp.ndx


