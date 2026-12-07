path := "C:/Users/Alexander Stegmaier/Documents/Git_Projects/hyperbolic-hofstadter-butterfly-python/GAP/";


#Define Groups:

f := FreeGroup("R", "S", "T"); 	#Free group with 3 generators

R := f.1;
S := f.2;
T := f.3;

rels := [ T^2, R^-3, (R * S)^2, (R * T)^2, (S * T)^2, S^-7, (R * S^-2)^4 ]; #Relation that defines automorphism group is regular map
#rels := [ T^2, R^-3, (R * S)^2, (R * T)^2, (S * T)^2, S^-7, S^-1 * R * S^-2 * R * S^-2 * R * S^-2 * R^-2 * S^-2 * R * S^-2 * R * S^-2 * R * S^-1 ];

g :=  f / rels; 				#Automorphism group of regular map
h := Subgroup(g, [g.2, g.3]); 	#Subgroup of transformations that leave central vertex invariant

#Print("generated group g and subgroup h \n");

# A list of relations for various regular maps is available at: https://www.math.auckland.ac.nz/~conder/RegularOrientableMaps101.txt
# Automorphism groups of regular maps could also be calculated from group of infinite {p,q} lattice as low-index normal subgroups. See for ex. https://github.com/FriedrichRober/LINS


#Define right cosets:

cosets_v := RightCosets(g, h);  #Right co-sets to h correspond to Vertices

#Print("generated right cosets\n");


l_v := Length(cosets_v);
l_v1 := Length(List(cosets_v[1]));


cosets_v_l := List([1..l_v],i -> List(cosets_v[i])); #Convert cosets to lists

cosets_v_l_nbrs := g.1 * cosets_v_l ;  #Left multiplication of first generator 

amat := List([1..l_v], i -> List([1..l_v], j -> 0)); #set up adjacency matrix

#Print("starting iteration..\n");

#Find adjacencies:
for i in [1 .. l_v - 1] do	for j in [i + 1 .. l_v] do
		if not IsEmpty(Intersection(cosets_v_l_nbrs[i], cosets_v_l[j])) then amat[i][j] := 1; amat[j][i] := 1; fi;
	od; 
od;

PrintTo(Concatenation(path,"amat.dat"), amat);

Print(amat);